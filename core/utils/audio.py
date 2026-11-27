"""Persistent resampling and exact framing; no per-chunk resampler resets."""

import numpy as np
import soxr


def mono_float(pcm: np.ndarray) -> np.ndarray:
    result = np.asarray(pcm, dtype=np.float32)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("Expected finite mono float PCM")
    return result


class Resampler:
    def __init__(self, source_hz: int, target_hz: int):
        self.stream = (
            None
            if source_hz == target_hz
            else soxr.ResampleStream(source_hz, target_hz, 1, dtype="float32", quality="LQ")
        )
        self.input_samples = 0
        self.output_samples = 0

    def push(self, pcm: np.ndarray, *, last: bool = False) -> np.ndarray:
        pcm = mono_float(pcm)
        self.input_samples += len(pcm)
        out = pcm.copy() if self.stream is None else self.stream.resample_chunk(pcm, last=last)
        self.output_samples += len(out)
        return out


class Framer:
    def __init__(self, size: int):
        self.size = size
        self.pending = np.empty(0, dtype=np.float32)

    def push(self, pcm: np.ndarray) -> list[np.ndarray]:
        data = np.concatenate((self.pending, mono_float(pcm)))
        end = len(data) // self.size * self.size
        result = [data[i : i + self.size].copy() for i in range(0, end, self.size)]
        self.pending = data[end:].copy()
        return result

    def finish(self) -> tuple[np.ndarray | None, int]:
        """Only valid at end of a file/session; return explicitly counted padding."""
        if not len(self.pending):
            return None, 0
        padding = self.size - len(self.pending)
        out = np.pad(self.pending, (0, padding))
        self.pending = np.empty(0, dtype=np.float32)
        return out, padding
