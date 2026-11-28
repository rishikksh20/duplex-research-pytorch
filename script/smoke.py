"""Explicit real-specialist smoke tests; no model is downloaded by the mock suite."""

import argparse
import asyncio
import json
import time
from dataclasses import asdict

import numpy as np
import soundfile as sf

from core.config import load_config
from core.registry import build_specialists
from core.utils.assets import verify_manifest
from core.utils.audio import Framer, Resampler


async def run(args):
    config = load_config(args.config or ["configs/mock.yaml"], args.set)
    verify_manifest(config)
    if args.component in {"llm", "tts"}:
        import torch

        torch.set_num_threads(config.runtime.cpu_threads)
        torch.manual_seed(config.seed)
    models = build_specialists(config)
    if args.component == "acoustic":
        await asyncio.to_thread(models.acoustic.load)
        size = round(config.models.acoustic.context_s * 16000)
        user = np.zeros((1, 2, size), dtype=np.float32)
        t = np.arange(size) / 16000
        user[0, 0] = 0.05 * np.sin(2 * np.pi * 180 * t)
        start = time.perf_counter()
        normal = await asyncio.to_thread(models.acoustic.infer, user)
        swapped = await asyncio.to_thread(models.acoustic.infer, user[:, ::-1].copy())
        print(
            json.dumps(
                {
                    "normal": normal,
                    "channel_swapped": swapped,
                    "duration_ms": (time.perf_counter() - start) * 1000,
                }
            )
        )
        return
    model = getattr(models, args.component)
    started = time.perf_counter()
    try:
        await model.start()
        loaded = time.perf_counter()
        first_ms = None
        output = []
        if args.component == "llm":
            async for chunk in model.stream([{"role": "user", "content": args.text}], 0, 32):
                first_ms = (
                    first_ms if first_ms is not None else (time.perf_counter() - loaded) * 1000
                )
                output.append(chunk)
                if args.cancel_after and time.perf_counter() - loaded >= args.cancel_after:
                    await model.cancel(0)
            output = "".join(output)
        elif args.component == "tts":
            async for chunk in model.stream(args.text, 0):
                first_ms = (
                    first_ms if first_ms is not None else (time.perf_counter() - loaded) * 1000
                )
                output.append(chunk)
                if args.cancel_after and time.perf_counter() - loaded >= args.cancel_after:
                    await model.cancel(0)
            generation_s = time.perf_counter() - loaded
            audio_s = sum(map(len, output)) / model.sample_rate
            if output:
                sf.write(args.output, np.concatenate(output), model.sample_rate)
            output = {
                "file": args.output,
                "samples": sum(map(len, output)),
                "audio_seconds": audio_s,
                "real_time_factor": generation_s / audio_s if audio_s else None,
            }
        elif args.component == "asr":
            if not args.file:
                raise ValueError("--file is required for ASR smoke testing")

            async def receive():
                nonlocal first_ms
                async for event in model.events():
                    if event.kind == "word" and first_ms is None:
                        first_ms = (time.perf_counter() - loaded) * 1000
                    output.append(
                        {"kind": event.kind, "text": event.text, "available_ns": event.observed_ns}
                    )

            receiver = asyncio.create_task(receive())
            try:
                sample = 0
                with sf.SoundFile(args.file) as source:
                    resampler = Resampler(source.samplerate, 24000)
                    framer = Framer(480)
                    deadline = asyncio.get_running_loop().time()
                    while len(chunk := source.read(4096, dtype="float32", always_2d=True)):
                        for frame in framer.push(resampler.push(chunk.mean(axis=1))):
                            await model.push(frame, sample)
                            sample += len(frame)
                            deadline += 0.02
                            await asyncio.sleep(
                                max(0, deadline - asyncio.get_running_loop().time())
                            )
                    frames = framer.push(resampler.push(np.empty(0, dtype=np.float32), last=True))
                    tail, _ = framer.finish()
                    if tail is not None:
                        frames.append(tail)
                    for frame in frames:
                        await model.push(frame, sample)
                        sample += len(frame)
                await model.finish()
            finally:
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
        print(
            json.dumps(
                {
                    "component": args.component,
                    "load_ms": (loaded - started) * 1000,
                    "first_output_ms": first_ms,
                    "elapsed_ms": (time.perf_counter() - loaded) * 1000,
                    "output": output,
                    "capabilities": asdict(model.capabilities),
                    "runtime_details": getattr(model, "runtime_details", {}),
                }
            )
        )
    finally:
        await model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=["asr", "llm", "tts", "acoustic"])
    parser.add_argument("--config", action="append")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--text", default="What is two plus two?")
    parser.add_argument("--file")
    parser.add_argument("--output", default="runs/tts-smoke.wav")
    parser.add_argument("--cancel-after", type=float, help="Cancel generation after N seconds")
    args = parser.parse_args()
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
