"""Versioned, bounded PCM messages for the single-session debug UI."""

import base64
import binascii
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from core.utils.audio import Framer, Resampler


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["start"]
    version: Literal[1] = 1
    mode: Literal["scenario", "microphone"]
    scenario: str = "basic"
    sample_rate: int = Field(default=24000, ge=8000, le=96000)
    silence_ms: int = Field(default=640, ge=160, le=2000)
    context_window_ms: int | None = Field(default=None, ge=0, le=1000)
    barge_in_grace_ms: int | None = Field(default=None, ge=0, le=400)
    prepared_id: str | None = Field(default=None, max_length=64)


def encode_pcm(pcm: np.ndarray) -> str:
    return base64.b64encode(np.asarray(pcm, dtype="<f4").tobytes()).decode("ascii")


def decode_pcm(value: str, expected_samples: int) -> np.ndarray:
    if not isinstance(value, str) or len(value) > (expected_samples * 4 + 2) // 3 * 4:
        raise ValueError("PCM payload exceeds the negotiated frame size")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 PCM") from exc
    if len(raw) != expected_samples * 4:
        raise ValueError("PCM packet does not match the negotiated frame size")
    pcm = np.frombuffer(raw, dtype="<f4").copy()
    if not np.isfinite(pcm).all() or np.any(np.abs(pcm) > 1.1):
        raise ValueError("PCM must contain finite normalized float32 samples")
    return pcm


class MicrophoneInput:
    def __init__(self, sample_rate: int, frame_ms: int = 20):
        if sample_rate * frame_ms % 1000:
            raise ValueError("Device sample rate must form integral capture frames")
        self.source_frame = sample_rate * frame_ms // 1000
        self.resampler = Resampler(sample_rate, 24000)
        self.framer = Framer(24000 * frame_ms // 1000)
        self.sequence = 0
        self.source_sample = 0
        self.wire_sample = 0

    async def push(self, message: dict, engine):
        if message.get("version") != 1:
            raise ValueError("Unsupported microphone protocol version")
        if (
            message.get("seq") != self.sequence
            or message.get("capture_sample") != self.source_sample
        ):
            raise ValueError("Microphone gap or duplicate; start a new session")
        pcm = decode_pcm(message.get("pcm"), self.source_frame)
        self.sequence += 1
        self.source_sample += len(pcm)
        for frame in self.framer.push(self.resampler.push(pcm)):
            await engine.push_audio(frame, self.wire_sample)
            self.wire_sample += len(frame)
