"""Single-writer asynchronous Stage 1 engine; workers only publish events."""

import asyncio
import contextlib
import random
import re
import sys
import time
from dataclasses import asdict

import numpy as np

from core.config import Config
from core.interfaces import ASREvent
from core.playback import Packet, SimulatedPlayback
from core.policy.actions import Decision
from core.policy.features import feature_vector
from core.policy.interface import PolicyController, create_policy
from core.policy.observations import semantic_texts, text_key
from core.policy.phrases import phrase_from_draft
from core.policy.rules import is_acknowledgement
from core.policy.text import SpeechTextFilter, spoken_text
from core.policy.utterance import context_ready, floor_ready, interpret_utterance
from core.registry import Specialists, build_specialists
from core.state import Segment, State
from core.utils.audio import Framer, Resampler, mono_float
from core.utils.platforms import cuda_memory_stats
from core.utils.trace import Trace


class DuplexEngine:
    def __init__(
        self, config: Config, specialists: Specialists | None = None, playback=None, observer=None
    ):
        if config.transport.type == "websocket" and playback is None:
            raise ValueError("WebSocket transport requires a browser playback adapter")
        self.config = config
        self.models = specialists or build_specialists(config)
        self.state = State()
        self.policy = create_policy(config)
        self.inbox: asyncio.Queue = asyncio.Queue(config.runtime.queue_size)
        self.playback = playback or SimulatedPlayback(
            max(1, config.buffers.audio_max_ms // config.runtime.audio_ms), config.audio.wire_hz
        )
        self.trace: Trace | None = None
        self.reducer = None
        self.tasks: set[asyncio.Task] = set()
        self.audio_space = asyncio.Event()
        self.draft_space = asyncio.Event()
        self.audio_space.set()
        self.draft_space.set()
        self.failed = asyncio.Event()
        self.error: BaseException | None = None
        self.segment_counter = 0
        self.packet_counter = 0
        self.last_played_pcm = np.empty(0, dtype=np.float32)
        self.vap_pending = False
        self.last_vap_request_ns = 0
        self.eof = False
        self.stop_requested = None
        self.observer = observer

    def _spawn(self, coroutine, name: str):
        task = asyncio.create_task(coroutine, name=name)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task):
        if not task.cancelled() and (error := task.exception()) is not None:
            self.error = error
            self.failed.set()
            if self.trace:
                self.trace.write("fault", task=task.get_name(), error=str(error))

    async def post(self, kind: str, payload=None):
        if self.error:
            raise RuntimeError("Duplex session failed") from self.error
        try:
            await asyncio.wait_for(
                self.inbox.put((kind, payload)), self.config.runtime.queue_timeout_s
            )
        except TimeoutError as exc:
            if self.trace:
                self.trace.write("queue_overload", event_kind=kind, capacity=self.inbox.maxsize)
            raise RuntimeError(
                "Event queue overloaded; session must stop without dropping audio"
            ) from exc

    async def start(self):
        from core.utils.assets import verify_manifest

        verify_manifest(self.config)
        self.trace = Trace(self.config, self.observer)
        try:
            await asyncio.to_thread(self._initialize_rng)
            if isinstance(self.policy, PolicyController):
                await self.policy.start()
            # Load independently, sequentially to make resource failures attributable.
            for name, model in (
                ("asr", self.models.asr),
                ("llm", self.models.llm),
                ("tts", self.models.tts),
            ):
                start = time.monotonic_ns()
                await model.start()
                self.trace.write(
                    "model_ready",
                    provider=name,
                    load_ms=(time.monotonic_ns() - start) / 1e6,
                    capabilities=asdict(model.capabilities),
                    runtime_details=getattr(model, "runtime_details", {}),
                )
            await asyncio.to_thread(self.models.acoustic.load)
            if (
                self.config.models.llm.provider == "hf"
                or self.config.models.tts.provider == "pocket"
            ):
                import torch

                torch.set_num_threads(self.config.runtime.cpu_threads)
            now = time.monotonic_ns()
            self.state.last_speech_ns = now
            self.state.speech_start_ns = now
            self.reducer = asyncio.create_task(self._run(), name="state-reducer")
            self.reducer.add_done_callback(self._task_done)
            await self.playback.start(self.post)
            self._spawn(self._asr_events(), "asr-events")
            self._spawn(self._clock(), "policy-clock")
        except BaseException:
            await self.close()
            raise

    def _initialize_rng(self):
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        if (
            self.config.models.llm.provider == "hf"
            or self.config.models.asr.provider == "whisper"
            or self.config.models.tts.provider == "pocket"
            or self.config.models.acoustic.provider == "vap"
            or self.config.policy.type == "gru"
            or self.config.policy.semantic_dim
        ):
            import torch

            torch.manual_seed(self.config.seed)
            torch.set_num_threads(self.config.runtime.cpu_threads)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
        if any(
            model.provider in {"mlx_whisper", "mlx", "pocket_mlx"}
            for model in (self.config.models.asr, self.config.models.llm, self.config.models.tts)
        ):
            import mlx.core as mx

            mx.random.seed(self.config.seed)

    async def push_audio(self, pcm: np.ndarray, capture_sample: int):
        pcm = mono_float(pcm).copy()
        expected = self.config.audio.wire_hz * self.config.runtime.audio_ms // 1000
        if len(pcm) != expected:
            raise ValueError(f"Capture packet must have {expected} samples")
        await self.post("capture", (pcm, capture_sample, time.monotonic_ns()))

    async def _clock(self):
        interval = self.config.runtime.policy_ms / 1000
        deadline = asyncio.get_running_loop().time()
        while True:
            deadline += interval
            await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))
            await self.post("tick", time.monotonic_ns())
            if deadline < asyncio.get_running_loop().time() - interval:
                deadline = asyncio.get_running_loop().time()

    async def _asr_events(self):
        async for event in self.models.asr.events():
            await self.post("asr", event)

    async def _run(self):
        while True:
            kind, payload = await self.inbox.get()
            try:
                if self.stop_requested is not None:
                    future = self.stop_requested
                    self.stop_requested = None
                    await self._reduce("stop", future)
                await self._reduce(kind, payload)
            finally:
                self.inbox.task_done()

    async def _reduce(self, kind, payload):
        state = self.state
        now = time.monotonic_ns()
        if kind == "capture":
            pcm, sample, observed_ns = payload
            if sample != state.capture_sample:
                raise ValueError("Non-contiguous capture; no audio may be silently discarded")
            # ASR is fed regardless of assistant activity, pause, or acoustic VAD.
            await asyncio.wait_for(
                self.models.asr.push(pcm, sample), self.config.runtime.queue_timeout_s
            )
            state.capture_sample += len(pcm)
            played = np.zeros_like(pcm)
            take = min(len(pcm), len(self.last_played_pcm))
            played[:take] = self.last_played_pcm[:take]
            self.last_played_pcm = self.last_played_pcm[take:]
            state.fast_features = self.models.acoustic.push(pcm, played)
            state.fast_features_ns = time.monotonic_ns()
            active = bool(state.fast_features["user_active"])
            if active:
                if not state.input_timing or (
                    not state.user_active
                    and sample - state.input_timing["end_sample"]
                    >= self.config.scheduler.silence_ms * self.config.audio.wire_hz // 1000
                ):
                    state.input_timing = {
                        "turn_id": state.input_timing.get("turn_id", 0) + 1,
                        "start_sample": sample,
                        "start_ns": observed_ns - round(len(pcm) / self.config.audio.wire_hz * 1e9),
                    }
                state.input_timing.update(end_sample=sample + len(pcm), end_ns=observed_ns)
                if not state.user_active:
                    state.speech_start_ns = observed_ns
                    self.trace.write("user_onset", capture_sample=sample)
                    if not getattr(self.policy, "learned_control", False) and (
                        state.queued_samples
                        or state.render_pending_samples
                        or state.synthesizing
                        or (
                            (state.generating or state.draft)
                            and (observed_ns - state.last_speech_ns) / 1e6
                            >= self.config.scheduler.silence_ms
                        )
                    ):
                        if not state.barge_in_pending and not state.paused:
                            state.barge_in_pending = True
                            state.barge_in_ns = observed_ns
                            state.utterance_start_length = len(state.user_text)
                            state.utterance_capture_sample = sample
                            state.utterance_cancelled = False
                            state.pause_text_length = len(state.user_text)
                            state.pause_revision = state.transcript_revision
                            state.pause_capture_sample = sample
                            self.trace.write(
                                "barge_in_candidate",
                                capture_sample=sample,
                                onset_ns=observed_ns,
                                grace_ms=self.config.scheduler.barge_in_grace_ms,
                            )
                state.last_speech_ns = observed_ns
                state.last_speech_sample = sample + len(pcm)
                if (
                    state.barge_in_pending
                    and not state.paused
                    and (observed_ns - state.barge_in_ns) / 1e6
                    >= self.config.scheduler.barge_in_grace_ms
                ):
                    self._pause(now, state.utterance_capture_sample)
            state.user_active = active
            self.trace.write(
                "capture",
                capture_sample=sample,
                samples=len(pcm),
                user_active=active,
                during_playback=state.playing,
                available_ns=observed_ns,
                input_timing=dict(state.input_timing),
            )
        elif kind == "asr":
            event: ASREvent = payload
            if event.observed_ns > now:
                raise ValueError("Future ASR observation rejected")
            self.trace.write("asr", event=asdict(event))
            if event.kind == "word":
                previous_length = len(state.user_text)
                punctuation = event.metadata.get("punctuation_only", False)
                state.user_text = (
                    state.user_text + ("" if punctuation else " ") + event.text
                ).strip()
                if len(state.user_text) > 16000:
                    raise RuntimeError(
                        "User transcript budget exceeded; finish/restart the session"
                    )
                state.context_version += 1
                state.last_word_ns = event.observed_ns
                if punctuation:
                    # Late punctuation belongs to the preceding user turn; it
                    # must not become a new question or trigger a takeover.
                    if state.recorded_user_length == previous_length:
                        for message in reversed(state.history):
                            if message["role"] == "user":
                                message["content"] += event.text
                                self.trace.write("conversation", entry=dict(message))
                                break
                        state.recorded_user_length = len(state.user_text)
                    return
                state.transcript_revision += 1
                state.context_updated_ns = now
                if not state.context_pending_ns:
                    state.context_pending_ns = now
                if state.barge_in_pending or state.paused or state.waiting_for_asr:
                    source_end = event.metadata.get("audio_end_sample", event.end_sample)
                    if isinstance(source_end, int) and source_end <= state.utterance_capture_sample:
                        state.utterance_start_length = len(state.user_text)
                        if state.barge_in_pending:
                            state.pause_revision = state.transcript_revision
                            state.pause_text_length = len(state.user_text)
                if state.paused or state.waiting_for_asr:
                    source_end = event.metadata.get("audio_end_sample", event.end_sample)
                    if isinstance(source_end, int) and source_end <= state.pause_capture_sample:
                        # The recognizer completed older captured audio after a barge-in.
                        # Preserve its text, but it is not evidence of the new utterance.
                        state.pause_revision = state.transcript_revision
                        state.pause_text_length = len(state.user_text)
                        if state.waiting_for_asr:
                            state.draft_revision = state.transcript_revision
                            state.answered_revision = state.transcript_revision
                        self.trace.write("asr_previous_input", source_end_sample=source_end)
                    else:
                        state.waiting_for_asr = False
                        state.interrupted_reply = True
                if is_acknowledgement(state.pending_user_text) and not state.paused:
                    state.barge_in_pending = False
                    state.answered_revision = state.transcript_revision
                    state.draft_revision = state.transcript_revision
                    self._record_history("user", state.pending_user_text, state.gen_id)
                    state.recorded_user_length = len(state.user_text)
            elif event.kind == "progress":
                processed = event.metadata["audio_end_sample"]
                if not state.asr_processed_sample <= processed <= state.capture_sample:
                    raise ValueError("Invalid ASR progress outside captured audio")
                state.asr_processed_sample = processed
                state.asr_progress_ns = event.observed_ns
                state.asr_pending_word = bool(event.metadata["pending_word"])
            elif event.kind == "semantic_vad":
                state.semantic_vad = event.probabilities
                state.semantic_vad_ns = event.observed_ns
        elif kind == "tick":
            # Snapshot at actual decision time; queued events never acquire backdated availability.
            tick_start = now
            vector = feature_vector(state, now, self.config.audio.wire_hz)
            self.trace.feature(vector, now)
            decision = self.policy.decide(state, now)
            if decision != Decision():
                self.trace.write("action", generation_id=state.gen_id, **asdict(decision))
            await self._dispatch(decision, now)
            state.last_policy_action = decision.indices()
            if isinstance(self.policy, PolicyController):
                self.trace.policy(self.policy.last_record, self.policy.schema)
                if self.policy.failed and not getattr(self.policy, "reported_failure", False):
                    self.trace.write(
                        "policy_fallback", reason=self.policy.failed, fallback="heuristic"
                    )
                    self.policy.reported_failure = True
                for request in self.policy.requests(state):
                    self._spawn(self._semantic(*request), f"semantic-{request[0]}")
            if (
                self.models.acoustic.model is not None
                and not self.vap_pending
                and (now - self.last_vap_request_ns) / 1e6 >= self.config.models.acoustic.update_ms
            ):
                self.vap_pending = True
                self.last_vap_request_ns = now
                self._spawn(self._acoustic(self.models.acoustic.snapshot()), "vap")
            self.trace.write(
                "policy_tick",
                scheduled_ns=payload,
                duration_ms=(time.monotonic_ns() - tick_start) / 1e6,
                lag_ms=max(0, (tick_start - payload) / 1e6),
            )
        elif kind == "policy_semantic":
            self.policy.encoding.discard(payload["channel"])
            texts = semantic_texts(state)
            if payload["generation_id"] == state.gen_id and payload["key"] == text_key(
                texts[payload["channel"]]
            ):
                state.policy_semantics[payload["channel"]] = payload
        elif kind == "llm_context":
            if payload["generation_id"] == state.gen_id:
                state.prompt_context = payload
                self.trace.write("llm_context", **payload)
        elif kind == "draft":
            gen_id, text, receipt = payload
            if gen_id == state.gen_id:
                state.draft += text
                self.trace.write("draft", generation_id=gen_id, text=text)
                self._update_draft_space()
            if not receipt.done():
                receipt.set_result(gen_id == state.gen_id)
        elif kind == "draft_done":
            if payload == state.gen_id:
                state.generating = False
                state.generation_done = True
                self.trace.write("draft_done", generation_id=payload)
        elif kind == "pcm":
            packet, receipt = payload
            if packet.gen_id != state.gen_id or state.stopped:
                self.trace.write("stale_pcm_rejected", generation_id=packet.gen_id)
                if not receipt.done():
                    receipt.set_result(True)
            elif (
                state.paused
                or state.output_paused
                or state.queued_samples + len(packet.pcm) > self._audio_limit
            ):
                self.audio_space.clear()
                if not receipt.done():
                    receipt.set_result(False)
            else:
                self.playback.enqueue(packet)
                state.queued_samples += len(packet.pcm)
                self.trace.write(
                    "pcm_sent",
                    generation_id=packet.gen_id,
                    segment_id=packet.segment_id,
                    sequence=packet.sequence,
                    samples=len(packet.pcm),
                    last=packet.last,
                )
                if not receipt.done():
                    receipt.set_result(True)
                if state.queued_samples >= self._audio_limit:
                    self.audio_space.clear()
        elif kind == "consumed":
            packet = payload
            if packet.gen_id == state.gen_id:
                state.queued_samples = max(0, state.queued_samples - len(packet.pcm))
                state.render_pending_samples += len(packet.pcm)
                if (
                    not state.paused
                    and not state.output_paused
                    and state.queued_samples
                    <= self.config.buffers.audio_target_ms * self.config.audio.wire_hz // 1000
                ):
                    self.audio_space.set()
            self.trace.write(
                "consumed",
                generation_id=packet.gen_id,
                sequence=packet.sequence,
                segment_id=packet.segment_id,
                samples=len(packet.pcm),
            )
        elif kind == "playback_timing":
            self.trace.write("playback_timing", **payload)
        elif kind == "played":
            packet = payload
            # In-flight rendered samples can ACK after cancellation; preserve what was heard.
            segment = state.segments.get((packet.gen_id, packet.segment_id))
            if segment:
                segment.played_samples += len(packet.pcm)
                if packet.last:
                    segment.complete = True
                    self._record_history(
                        "assistant", segment.text, packet.gen_id, segment_id=packet.segment_id
                    )
                    self.trace.write("played_text", generation_id=packet.gen_id, text=segment.text)
                    state.segments.pop((packet.gen_id, packet.segment_id), None)
                elif packet.gen_id != state.gen_id and not getattr(
                    self.playback, "acknowledges_flush", False
                ):
                    if not segment.interrupted:
                        self._mark_interrupted(segment)
                    state.segments.pop((packet.gen_id, packet.segment_id), None)
            if packet.gen_id == state.gen_id:
                if getattr(self.playback, "acknowledges_consumption", False):
                    state.render_pending_samples = max(
                        0, state.render_pending_samples - len(packet.pcm)
                    )
                else:
                    state.queued_samples = max(0, state.queued_samples - len(packet.pcm))
            self.last_played_pcm = np.concatenate((self.last_played_pcm, packet.pcm))[-24000:]
            self.trace.write(
                "played",
                generation_id=packet.gen_id,
                sequence=packet.sequence,
                segment_id=packet.segment_id,
                samples=len(packet.pcm),
                last=packet.last,
            )
            if (
                not state.paused
                and not state.output_paused
                and state.queued_samples
                <= self.config.buffers.audio_target_ms * self.config.audio.wire_hz // 1000
            ):
                self.audio_space.set()
            if (
                not getattr(self.playback, "acknowledges_consumption", False)
                and not state.queued_samples
                and state.synthesizing
                and not packet.last
            ):
                self.trace.write("audio_starvation", generation_id=packet.gen_id)
            self._maybe_complete()
        elif kind == "tts_done":
            if payload == state.gen_id:
                state.synthesizing = False
                self._maybe_complete()
        elif kind == "vap":
            state.vap_features, state.vap_ns = payload
            self.vap_pending = False
        elif kind == "tts_pcm":
            gen_id, segment_id, observed_ns = payload
            if gen_id == state.gen_id:
                self.trace.write(
                    "tts_first_pcm",
                    generation_id=gen_id,
                    segment_id=segment_id,
                    available_ns=observed_ns,
                )
        elif kind == "interrupt":
            state.interrupted_reply = True
            state.pause_capture_sample = state.capture_sample
            state.pause_revision = state.transcript_revision
            state.pause_text_length = len(state.user_text)
            await self._invalidate("manual_interrupt")
            state.waiting_for_asr = True
            state.draft_revision = state.transcript_revision
            state.answered_revision = state.transcript_revision
            payload.set_result(True)
        elif kind == "output_pause":
            paused, receipt = payload
            state.output_paused = paused
            if paused:
                self.audio_space.clear()
                self.playback.pause()
            else:
                # Reconcile speech captured during the hold before releasing old PCM.
                if (
                    state.transcript_revision > state.draft_revision
                    and state.latest_user_text
                    and not is_acknowledgement(state.latest_user_text)
                    and not state.paused
                ):
                    self._pause(now)
                await self._dispatch(self.policy.decide(state, now), now)
                if not state.paused:
                    self.playback.resume()
                    self.audio_space.set()
            self.trace.write("output_pause", paused=paused, generation_id=state.gen_id)
            receipt.set_result(True)
        elif kind == "playback_flushed":
            for key, segment in list(state.segments.items()):
                if segment.gen_id < payload:
                    if segment.played_samples and not segment.interrupted:
                        self._mark_interrupted(segment)
                    state.segments.pop(key)
            self.trace.write("playback_flushed", generation_id=payload)
        elif kind == "stop":
            await self._invalidate("emergency_stop")
            state.stopped = True
            if not payload.done():
                payload.set_result(True)
        elif kind == "eof":
            payload.set_result(True)

    @property
    def _audio_limit(self):
        return self.config.buffers.audio_max_ms * self.config.audio.wire_hz // 1000

    def _update_draft_space(self):
        # HF streamers may prefix the next chunk with its word separator. Leave
        # room for the unfinished final word so phrase commitment can progress.
        words = len(re.findall(r"\S+\s+", self.state.draft))
        max_words = max(
            1, int(self.config.buffers.text_lead_ms / 1000 * self.config.scheduler.words_per_second)
        )
        # Conservative byte proxy also bounds unusually long words/token chunks.
        byte_limit = len(self.state.draft.encode()) >= self.config.buffers.draft_tokens * 4
        if (
            byte_limit
            and not phrase_from_draft(self.state.draft, self.state.generation_done, self.config)[0]
        ):
            raise RuntimeError(
                "Draft budget exhausted before a complete phrase; increase buffers.draft_tokens"
            )
        if words >= max_words or byte_limit:
            self.draft_space.clear()
        else:
            self.draft_space.set()

    async def _dispatch(self, decision, now):
        state = self.state
        if state.stopped or state.output_paused:
            return
        if decision.floor == "YIELD":
            utterance = interpret_utterance(state.latest_user_text)
            cancelled = utterance.cancels and decision.generation == "IDLE"
            finish_cancel = (
                cancelled
                and utterance.kind == "cancel"
                and floor_ready(state, now, self.config)
                and context_ready(state, now, self.config)
            )
            wait_for_input = state.paused and decision.generation == "IDLE" and not cancelled
            state.interrupted_reply = True
            await self._invalidate("spoken_cancel" if cancelled else "yield")
            if cancelled:
                state.utterance_cancelled = True
                state.waiting_for_asr = False
                self.trace.write(
                    "utterance", utterance=asdict(utterance), generation_id=state.gen_id
                )
            if finish_cancel:
                # A completed stop-only turn is handled by the controller, not an empty LLM reply.
                self._record_history("user", state.pending_user_text, state.gen_id)
                state.answered_revision = state.draft_revision = state.transcript_revision
                state.revisions = 0
                state.user_text = ""
                state.recorded_user_length = state.utterance_start_length = 0
                state.context_pending_ns = 0
                state.interrupted_reply = False
                state.barge_in_ns = 0
                state.utterance_cancelled = False
                self.trace.write("user_cancelled", generation_id=state.gen_id)
            if wait_for_input:
                state.waiting_for_asr = True
                state.draft_revision = state.transcript_revision
                state.answered_revision = state.transcript_revision
                self.trace.write(
                    "awaiting_asr",
                    generation_id=state.gen_id,
                    after_capture_sample=state.pause_capture_sample,
                )
        elif decision.floor == "PAUSE":
            self._pause(now)
        elif decision.floor == "RESUME":
            if is_acknowledgement(state.pending_user_text):
                self._record_history("user", state.pending_user_text, state.gen_id)
                state.recorded_user_length = len(state.user_text)
            state.paused = False
            state.answered_revision = state.transcript_revision
            state.draft_revision = state.transcript_revision
            state.draft_text_length = len(state.user_text)
            self.playback.resume()
            self.audio_space.set()
        if decision.generation in {"DRAFT", "REVISE"}:
            if decision.floor != "YIELD":
                await self._invalidate(
                    "revise" if decision.generation == "REVISE" else "new_response"
                )
            state.generating = True
            state.waiting_for_asr = False
            state.generation_done = False
            state.draft_revision = state.transcript_revision
            state.draft_text_length = len(state.user_text)
            state.last_draft_ns = now
            state.utterance_cancelled |= interpret_utterance(state.latest_user_text).cancels
            context_wait_ms = (
                max(0, (now - state.context_pending_ns) / 1e6) if state.context_pending_ns else 0
            )
            state.context_pending_ns = 0
            state.revisions += 1
            messages = state.messages(self.config.models.llm.system_prompt)
            state.response_timing = dict(state.input_timing)
            state.response_timing_committed = False
            state.prompt_context = {
                "generation_id": state.gen_id,
                "included_messages": len(messages) - 1,
                "omitted_messages": 0,
                "history_evicted": max(0, state.history_sequence - len(state.history)),
            }
            self.trace.write(
                "llm_request",
                generation_id=state.gen_id,
                transcript_revision=state.transcript_revision,
                pending_user_text=state.pending_user_text,
                utterance=asdict(interpret_utterance(state.latest_user_text)),
                context_wait_ms=context_wait_ms,
                input_timing=state.response_timing,
                history_entries=len(state.history),
                prompt_messages=len(messages),
                history_evicted=state.prompt_context["history_evicted"],
            )
            self._spawn(
                self._generate(state.gen_id, messages),
                f"llm-{state.gen_id}",
            )
        if decision.emission == "EMIT" and not state.paused and not state.synthesizing:
            phrase, rest = phrase_from_draft(state.draft, state.generation_done, self.config)
            if phrase:
                state.draft = rest
                self._update_draft_space()
                self._emit(phrase)
        if (
            decision.acknowledgement == "ACK"
            and not state.queued_samples
            and not state.render_pending_samples
            and not state.synthesizing
        ):
            state.last_ack_ns = now
            self._emit("Mm-hmm.", acknowledgement=True)

    def _pause(self, now, capture_sample=None):
        if not self.state.paused:
            self.state.paused = True
            self.state.pause_ns = now
            if not self.state.barge_in_pending:
                self.state.pause_text_length = self.state.draft_text_length
                self.state.pause_revision = self.state.draft_revision
                self.state.pause_capture_sample = (
                    self.state.capture_sample if capture_sample is None else capture_sample
                )
                self.state.utterance_start_length = self.state.pause_text_length
                self.state.utterance_capture_sample = self.state.pause_capture_sample
            self.state.barge_in_pending = False
            self.state.interrupted_reply = True
            self.audio_space.clear()
            self.playback.pause()
            self.trace.write("pause", generation_id=self.state.gen_id)
            if capture_sample is not None and isinstance(self.policy, PolicyController):
                self.state.last_policy_action = (1, 0, 0, 0)
                self.trace.write("policy_override", source="acoustic_onset", action="PAUSE")

    async def _invalidate(self, reason):
        old = self.state.gen_id
        self.state.gen_id += 1
        in_flight = self.playback.flush(self.state.gen_id)
        if self.state.output_paused:
            self.playback.pause()
        await self.models.llm.cancel(old)
        await self.models.tts.cancel(old)
        for key, segment in list(self.state.segments.items()):
            if segment.gen_id == old:
                if (
                    segment.played_samples
                    and not segment.complete
                    and (
                        key not in in_flight
                        or not getattr(self.playback, "acknowledges_flush", False)
                    )
                ):
                    self._mark_interrupted(segment)
                if key not in in_flight:
                    self.state.segments.pop(key)
        self.state.queued_samples = 0
        self.state.render_pending_samples = 0
        self.state.draft = ""
        self.state.generating = False
        self.state.generation_done = False
        self.state.synthesizing = False
        self.state.paused = False
        self.state.barge_in_pending = False
        if self.state.output_paused:
            self.audio_space.clear()
        else:
            self.audio_space.set()
        self.draft_space.set()
        self.trace.write(
            "flush",
            generation_id=old,
            next_generation_id=self.state.gen_id,
            reason=reason,
            render_in_flight=bool(in_flight),
        )

    def _mark_interrupted(self, segment):
        if segment.interrupted:
            return
        segment.interrupted = True
        self._record_history(
            "assistant",
            "",
            segment.gen_id,
            segment_id=segment.segment_id,
            interrupted=True,
            played_samples=segment.played_samples,
        )
        self.trace.write(
            "interruption",
            generation_id=segment.gen_id,
            segment_id=segment.segment_id,
            played_samples=segment.played_samples,
        )

    def _record_history(self, role, content, generation_id, **metadata):
        entry = self.state.record_history(role, content, generation_id, **metadata)
        # Append-only upserts preserve the full session, even after the bounded
        # prompt cache evicts older entries. Late receipts retain their entry ID.
        self.trace.write("conversation", entry=entry)

    def _emit(self, phrase, acknowledgement=False):
        phrase = spoken_text(phrase).strip()
        if not phrase:
            return
        self.segment_counter += 1
        state = self.state
        pending_user = state.user_text[state.recorded_user_length :].strip()
        if pending_user:
            self._record_history("user", pending_user, state.gen_id)
            state.recorded_user_length = len(state.user_text)
        if not state.response_timing_committed and not acknowledgement:
            if state.response_timing.get("turn_id") == state.input_timing.get("turn_id"):
                state.response_timing = dict(state.input_timing)
            state.response_timing_committed = True
        timing = {} if acknowledgement else dict(state.response_timing)
        segment = Segment(state.gen_id, self.segment_counter, phrase, input_timing=timing)
        state.segments[(segment.gen_id, segment.segment_id)] = segment
        state.synthesizing = True
        self.trace.write(
            "commit",
            generation_id=segment.gen_id,
            segment_id=segment.segment_id,
            text=phrase,
            input_timing=timing,
        )
        self._spawn(self._synthesize(segment), f"tts-{segment.gen_id}-{segment.segment_id}")

    async def _generate(self, gen_id, messages):
        stream = self.models.llm.stream(messages, gen_id, self.config.models.llm.max_new_tokens)
        text_filter = SpeechTextFilter()
        has_text = False
        context_reported = False

        async def publish(text):
            nonlocal has_text
            if not text:
                return True
            has_text |= bool(text.strip())
            await self.draft_space.wait()
            if gen_id != self.state.gen_id:
                return False
            receipt = asyncio.get_running_loop().create_future()
            await self.post("draft", (gen_id, text, receipt))
            return await receipt

        try:
            async for text in stream:
                if gen_id != self.state.gen_id:
                    break
                if not context_reported:
                    report = getattr(self.models.llm, "context_report", None)
                    if report and report["generation_id"] == gen_id:
                        await self.post(
                            "llm_context",
                            {
                                **report,
                                "history_evicted": self.state.prompt_context.get(
                                    "history_evicted", 0
                                ),
                            },
                        )
                        context_reported = True
                if not await publish(text_filter.push(text)):
                    break
            if gen_id == self.state.gen_id:
                await publish(text_filter.push("", final=True))
                if not has_text:
                    raise RuntimeError("Language model produced no speakable response")
            await self.post("draft_done", gen_id)
        finally:
            await stream.aclose()

    async def _synthesize(self, segment):
        gen_id = segment.gen_id
        rate = self.config.audio.wire_hz
        framer = Framer(rate * self.config.runtime.audio_ms // 1000)
        resampler = Resampler(self.models.tts.sample_rate, rate)
        stream = self.models.tts.stream(segment.text, gen_id)
        previous = None
        first_pcm = True

        async def send(pcm, last=False):
            self.packet_counter += 1
            packet = Packet(
                gen_id, segment.segment_id, self.packet_counter, pcm, last, segment.input_timing
            )
            while gen_id == self.state.gen_id:
                await self.audio_space.wait()
                receipt = asyncio.get_running_loop().create_future()
                await self.post("pcm", (packet, receipt))
                if await receipt:
                    return

        try:
            async for chunk in stream:
                if gen_id != self.state.gen_id:
                    break
                if first_pcm:
                    first_pcm = False
                    await self.post("tts_pcm", (gen_id, segment.segment_id, time.monotonic_ns()))
                for packet_pcm in framer.push(resampler.push(chunk)):
                    if previous is not None:
                        await send(previous)
                    previous = packet_pcm
            if gen_id == self.state.gen_id:
                for packet_pcm in framer.push(
                    resampler.push(np.empty(0, dtype=np.float32), last=True)
                ):
                    if previous is not None:
                        await send(previous)
                    previous = packet_pcm
                tail, _ = framer.finish()
                if tail is not None:
                    if previous is not None:
                        await send(previous)
                    previous = tail
                if previous is None:
                    raise RuntimeError("TTS returned no audio")
                await send(previous, last=True)
            await self.post("tts_done", gen_id)
        finally:
            await stream.aclose()

    async def _acoustic(self, snapshot):
        result = await asyncio.to_thread(self.models.acoustic.infer, snapshot)
        await self.post("vap", (result, time.monotonic_ns()))

    async def _semantic(self, channel, text, generation_id):
        result = await self.policy.encode(channel, text, generation_id)
        if result:
            result["observed_ns"] = time.monotonic_ns()
            await self.post("policy_semantic", result)

    def _maybe_complete(self):
        state = self.state
        if (
            state.generation_done
            and not state.generating
            and not state.synthesizing
            and not state.draft.strip()
            and not state.queued_samples
            and not state.render_pending_samples
        ):
            state.answered_revision = state.draft_revision
            state.generation_done = False
            state.revisions = 0
            self.trace.write("response_complete", generation_id=state.gen_id)
            if state.answered_revision == state.transcript_revision:
                state.user_text = ""
                state.recorded_user_length = 0
                state.utterance_start_length = 0
                state.context_pending_ns = 0
                state.barge_in_ns = 0
                state.utterance_cancelled = False
                state.interrupted_reply = False

    async def finish_input(self):
        while not self.inbox.empty():
            if self.error:
                raise RuntimeError("Duplex session failed") from self.error
            await asyncio.sleep(0.005)
        if self.error:
            raise RuntimeError("Duplex session failed") from self.error
        await self.models.asr.finish()
        self.eof = True

    async def wait_idle(self, timeout_s: float = 15):
        deadline = time.monotonic() + timeout_s
        stable = None
        while time.monotonic() < deadline:
            if self.error:
                raise RuntimeError("Duplex session failed") from self.error
            if self.state.output_paused:
                # A deliberate user hold is not a failed model/transport deadline.
                deadline = time.monotonic() + timeout_s
            active = (
                self.state.generating
                or self.state.synthesizing
                or self.state.queued_samples
                or self.state.render_pending_samples
                or self.state.draft.strip()
                or self.state.transcript_revision > self.state.answered_revision
            )
            if not active:
                stable = stable or time.monotonic()
                if time.monotonic() - stable > 0.8:
                    return
            else:
                stable = None
            await asyncio.sleep(0.02)
        raise TimeoutError("Runtime did not become idle within the configured deadline")

    async def emergency_stop(self):
        if self.reducer and not self.reducer.done():
            future = asyncio.get_running_loop().create_future()
            self.stop_requested = future
            # A full queue already wakes the reducer; never wait behind capture backlog.
            with contextlib.suppress(asyncio.QueueFull):
                self.inbox.put_nowait(("wake", None))
            await asyncio.wait_for(future, self.config.runtime.cancel_timeout_s)

    async def interrupt(self):
        future = asyncio.get_running_loop().create_future()
        await self.post("interrupt", future)
        await asyncio.wait_for(future, self.config.runtime.cancel_timeout_s)

    async def pause_output(self, paused: bool):
        if not isinstance(paused, bool):
            raise ValueError("Output pause must be a boolean")
        future = asyncio.get_running_loop().create_future()
        await self.post("output_pause", (paused, future))
        await asyncio.wait_for(future, self.config.runtime.cancel_timeout_s)

    async def close(self):
        if self.reducer and not self.reducer.done() and not self.error and not self.state.stopped:
            await self.emergency_stop()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            results = await asyncio.gather(*list(self.tasks), return_exceptions=True)
            for result in results:
                if isinstance(result, Exception) and self.trace:
                    self.trace.write("shutdown_fault", error=str(result))
        if self.reducer:
            self.reducer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.reducer
        await self.playback.close()
        for model in (self.models.asr, self.models.llm, self.models.tts):
            await model.close()
        if isinstance(self.policy, PolicyController):
            await self.policy.close()
        if self.trace:
            if "torch" in sys.modules:
                import torch

                devices = [
                    model.device
                    for model in (
                        self.config.models.llm,
                        self.config.models.tts,
                        self.config.models.acoustic,
                    )
                    if model.provider not in {"mock", "energy"}
                ]
                if self.config.models.asr.provider == "whisper":
                    devices.append(self.config.models.asr.device)
                try:
                    for resource in cuda_memory_stats(torch, devices):
                        self.trace.write("gpu_resources", **resource)
                except Exception as exc:
                    self.trace.write("gpu_resource_error", error=str(exc))
            self.trace.close()
