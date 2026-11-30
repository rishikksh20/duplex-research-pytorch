"""Real-time-paced synthetic fixtures and file capture; no offline lookahead."""

import asyncio
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from core.utils.audio import Framer, Resampler


def load_scenario(path: str | Path) -> dict:
    scenario = json.loads(Path(path).read_text())
    scenario["events"] = []
    for raw in scenario.get("asr", []):
        event = {key: value for key, value in raw.items() if key not in {"at_ms", "start_ms"}}
        event["at_sample"] = round(raw["at_ms"] * 24)
        if "start_ms" in raw:
            event["start_sample"] = round(raw["start_ms"] * 24)
        scenario["events"].append(event)
    return scenario


async def replay_scenario(engine, scenario):
    rate = engine.config.audio.wire_hz
    frame_ms = engine.config.runtime.audio_ms
    count = round(rate * frame_ms / 1000)
    loop = asyncio.get_running_loop()
    start = loop.time()
    offset = engine.state.capture_sample
    for sample in range(0, round(scenario["duration_ms"] * rate / 1000), count):
        at_ms = sample / rate * 1000
        active = any(begin <= at_ms < end for begin, end in scenario["speech_spans_ms"])
        pcm = np.zeros(count, dtype=np.float32)
        if active:
            t = np.arange(sample, sample + count) / rate
            pcm = (0.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        await engine.push_audio(pcm, offset + sample)
        await asyncio.sleep(max(0, start + (sample + count) / rate - loop.time()))


async def replay_file(engine, path: str | Path):
    rate = engine.config.audio.wire_hz
    frame_size = rate * engine.config.runtime.audio_ms // 1000
    framer = Framer(frame_size)
    sample = 0
    loop = asyncio.get_running_loop()
    start = loop.time()

    async def send(frame):
        nonlocal sample
        await engine.push_audio(frame, sample)
        sample += len(frame)
        await asyncio.sleep(max(0, start + sample / rate - loop.time()))

    with sf.SoundFile(path) as source:
        resampler = Resampler(source.samplerate, rate)
        while len(block := source.read(4096, dtype="float32", always_2d=True)):
            for frame in framer.push(resampler.push(block.mean(axis=1))):
                await send(frame)
        for frame in framer.push(resampler.push(np.empty(0, dtype=np.float32), last=True)):
            await send(frame)
        tail, padding = framer.finish()
        if tail is not None:
            engine.trace.write("file_capture_padding", samples=padding)
            await send(tail)
    # Real post-file silence advances the acoustic endpoint detector explicitly.
    for _ in range(1000 // engine.config.runtime.audio_ms):
        await send(np.zeros(frame_size, dtype=np.float32))
