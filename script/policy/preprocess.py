"""Real-time, separate-channel human input preprocessing without fabricated runtime labels."""

import asyncio
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from core.acoustic import AcousticEncoder
from core.policy.interface import PolicyController, policy_schema
from core.policy.masks import ActionContext, action_masks
from core.policy.observations import observe, semantic_texts, text_key
from core.registry import build_specialists
from core.state import State
from core.utils.assets import sha256
from core.utils.audio import Framer, Resampler
from core.utils.model_cache import atomic_json
from script.policy.dataset import save_episode

RUNTIME_ONLY = {
    "paused",
    "draft_words",
    "queued_ms",
    "generating",
    "context_version",
    "synthesizing",
    "generation_done",
    "render_pending_ms",
    "waiting_for_asr",
    "newer_context",
    "phrase_ready",
    "revision_count",
    "draft_age_ms",
    "ack_age_ms",
}


async def collect_dialogue(source, config, directory, asr=None):
    if config.models.asr.provider == "mock" and asr is None:
        raise ValueError("Human audio requires an explicitly selected real ASR provider")
    if not source.get("license") or len(source.get("speakers", [])) != 2:
        raise ValueError(
            "Dual-channel input requires a license and two explicit speaker identities"
        )
    if asr is None and not config.models.asr.revision:
        raise ValueError("Human preprocessing requires a pinned ASR revision")
    if source.get("offset_samples", 0) or source.get("drift_ppm", 0):
        raise ValueError(
            "Prealign separate tracks; nonzero offsets/drift are not silently corrected"
        )
    schema, state = policy_schema(config), State()
    if config.models.asr.provider in {"whisper", "nemotron"} or config.policy.semantic_dim:
        import torch

        torch.set_num_threads(config.runtime.cpu_threads)
    asr = asr or build_specialists(config).asr
    acoustic = AcousticEncoder(config.models.acoustic)
    await asyncio.to_thread(acoustic.load)
    incoming = asyncio.Queue(config.runtime.queue_size)
    rows, received, sample = [], [], 0
    controller = PolicyController(config)
    jobs = set()

    async def reader():
        async for event in asr.events():
            await incoming.put(("asr", event))

    async def encode(request):
        try:
            result = await controller.encode(*request)
            result["observed_ns"] = time.monotonic_ns()
            await incoming.put(("semantic", result))
        except Exception as error:
            await incoming.put(("error", error))

    def drain():
        while not incoming.empty():
            kind, event = incoming.get_nowait()
            if kind == "error":
                raise event
            if kind == "semantic":
                controller.encoding.discard(event["channel"])
                if event["key"] == text_key(semantic_texts(state)[event["channel"]]):
                    state.policy_semantics[event["channel"]] = event
                continue
            received.append(asdict(event))
            if event.kind == "word":
                state.user_text = (
                    state.user_text
                    + ("" if event.metadata.get("punctuation_only") else " ")
                    + event.text
                ).strip()
                state.transcript_revision += 1
                state.last_word_ns = event.observed_ns
            elif event.kind == "semantic_vad":
                state.semantic_vad, state.semantic_vad_ns = event.probabilities, event.observed_ns
            elif event.kind == "progress":
                state.asr_processed_sample = event.metadata["audio_end_sample"]
                state.asr_progress_ns = event.observed_ns
                state.asr_pending_word = event.metadata["pending_word"]

    receive = None
    padding = 0
    load_start = asyncio.get_running_loop().time()
    start = load_start
    try:
        await asr.start()
        await controller.start()
        receive = asyncio.create_task(reader())
        # Weight loading is not elapsed microphone time. Start pacing only once
        # consumers are ready, so initial audio is never fed in a catch-up burst.
        start = asyncio.get_running_loop().time()
        user_channel = source.get("user_channel", 0)
        if user_channel not in (0, 1):
            raise ValueError("user_channel must be 0 or 1")
        with sf.SoundFile(source["audio"]) as audio:
            if audio.channels != 2 or len(audio) / audio.samplerate > 3600:
                raise ValueError("Expected at most one hour of aligned two-channel audio")
            resamplers = [Resampler(audio.samplerate, 24000) for _ in range(2)]
            framers = [Framer(480) for _ in range(2)]

            async def frame(user, partner):
                nonlocal sample
                now = time.monotonic_ns()
                await asyncio.wait_for(asr.push(user, sample), config.runtime.queue_timeout_s)
                state.fast_features = acoustic.push(user, partner)
                state.fast_features_ns = time.monotonic_ns()
                sample += len(user)
                state.capture_sample = sample
                active = bool(state.fast_features["user_active"])
                if active:
                    if not state.user_active:
                        state.speech_start_ns = now
                    state.last_speech_ns = now
                    state.last_speech_sample = sample
                state.user_active = active
                drain()
                if sample % 1920 == 0:
                    if acoustic.model is not None:
                        snapshot = acoustic.snapshot()
                        state.vap_features = await asyncio.to_thread(acoustic.infer, snapshot)
                        state.vap_ns = time.monotonic_ns()
                    observation = observe(
                        state, time.monotonic_ns(), config, schema, state.policy_semantics
                    )
                    partner_active = (
                        state.fast_features["played_rms"] >= config.models.acoustic.energy_threshold
                    )
                    context = ActionContext.from_array(observation["context"])
                    context = replace(
                        context,
                        response=partner_active,
                        playing=partner_active,
                        pending=False,
                        newer=False,
                        valid_generation=False,
                        ack_ready=True,
                        phrase=False,
                    )
                    observation["context"] = context.array()
                    observation["x"][schema.names.index("playing")] = float(partner_active)
                    for i, name in enumerate(schema.names):
                        if name in RUNTIME_ONLY or name.startswith("last_"):
                            observation["present"][i] = False
                            observation["x"][i] = 0
                    rows.append(observation)
                    for request in controller.requests(state):
                        job = asyncio.create_task(encode(request))
                        jobs.add(job)
                        job.add_done_callback(jobs.discard)
                if receive.done() and receive.exception():
                    raise receive.exception()
                await asyncio.sleep(
                    max(0, start + sample / 24000 - asyncio.get_running_loop().time())
                )

            while len(block := audio.read(4096, dtype="float32", always_2d=True)):
                pair = [framers[c].push(resamplers[c].push(block[:, c])) for c in range(2)]
                for left, right in zip(*pair, strict=True):
                    await frame((left, right)[user_channel], (left, right)[1 - user_channel])
            pair = [
                framers[c].push(resamplers[c].push(np.empty(0, np.float32), last=True))
                for c in range(2)
            ]
            for left, right in zip(*pair, strict=True):
                await frame((left, right)[user_channel], (left, right)[1 - user_channel])
            tail = [framer.finish() for framer in framers]
            if tail[0][0] is not None:
                padding = tail[0][1]
                await frame(tail[user_channel][0], tail[1 - user_channel][0])
        finish = asyncio.create_task(asyncio.wait_for(asr.finish(), 15))
        while not finish.done():
            drain()
            if receive.done() and receive.exception():
                raise receive.exception()
            await asyncio.sleep(0.005)
        await finish
        await asyncio.sleep(0)
        drain()
    finally:
        if receive:
            receive.cancel()
        for job in jobs:
            job.cancel()
        await asyncio.gather(*([receive] if receive else []), *jobs, return_exceptions=True)
        await asr.close()
        await controller.close()
    if not rows:
        raise ValueError("Recording must provide at least one complete 80 ms observation tick")
    targets = np.full((len(rows), 4), -1, np.int64)
    valid = np.zeros_like(targets, np.bool_)
    for label in source.get("labels", []):
        tick, head, action = label["tick"], label["head"], label["action"]
        if head not in (0, 3) or not label.get("provenance") or not 0 <= tick < len(rows):
            raise ValueError("Human labels are floor/ACK only and require provenance")
        confidence = label.get("confidence", 1)
        if not 0 < confidence <= 1:
            raise ValueError("Invalid human label confidence")
        if confidence < 0.5:
            continue  # Ambiguous labels remain in annotation provenance, not in the loss.
        targets[tick, head] = action
        valid[tick, head] = True
    data = {key: np.stack([row[key] for row in rows]) for key in rows[0]} | {
        "target": targets,
        "head_valid": valid,
        "schema_hash": np.asarray(schema.hash),
        "events": source.get("events", []),
        "path": source.get("path", "observed"),
    }
    # Unknown heads use no-op placeholders only for conditioning, never as labels.
    for row, target, flags in zip(rows, targets, valid, strict=True):
        masks = action_masks(ActionContext.from_array(row["context"]), np.maximum(target, 0))
        for head, known in enumerate(flags):
            if known and not masks[head][target[head]]:
                raise ValueError("Human action label conflicts with observed state")
    files = await asyncio.to_thread(save_episode, directory, source["episode_id"], schema, data)
    await asyncio.to_thread(
        Path(directory, f"{source['episode_id']}.asr.jsonl").write_text,
        "".join(json.dumps(event) + "\n" for event in received),
    )
    annotation_path = Path(directory, f"{source['episode_id']}.annotations.json")
    await asyncio.to_thread(
        atomic_json,
        annotation_path,
        {"labels": source.get("labels", []), "events": source.get("events", [])},
    )
    record = {k: v for k, v in source.items() if k not in {"audio", "labels", "events"}}
    record.update(
        files,
        frame_ms=80,
        asr=config.models.asr.model_dump(mode="json"),
        processing_rate="realtime_paced",
        file_padding_samples=padding,
        offset_samples=0,
        drift_ppm=0,
        note="Human tracks provide no draft, compute or pending-audio labels",
        annotations_file=annotation_path.name,
        annotations_sha256=await asyncio.to_thread(sha256, annotation_path),
        audio_sha256=await asyncio.to_thread(sha256, source["audio"]),
        processing_seconds=asyncio.get_running_loop().time() - start,
        model_load_seconds=start - load_start,
        captured_seconds=sample / 24000,
        asr_runtime=getattr(asr, "runtime_details", {}),
    )
    return schema, record
