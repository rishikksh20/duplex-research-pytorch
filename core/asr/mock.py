import asyncio
import time
from collections.abc import AsyncIterator

import numpy as np

from core.interfaces import ASREvent, Capabilities


class MockASR:
    """Scripted arrival events, never a pretend recognizer of arbitrary audio."""

    capabilities = Capabilities(incremental_text=True, word_alignment=True, semantic_vad=True)

    def __init__(self, events: list[dict] | None = None, queue_size: int = 128):
        self.script = sorted(events or [], key=lambda event: event["at_sample"])
        self.index = 0
        self.received_samples = 0
        self.queue: asyncio.Queue = asyncio.Queue(queue_size)

    async def start(self):
        pass

    def schedule(self, events, offset):
        """Replace an exhausted fixture for another turn in the same mock session."""
        if self.index != len(self.script) or offset != self.received_samples:
            raise ValueError("Previous scripted input must finish before scheduling another turn")
        self.script = sorted(
            (
                {
                    key: value + offset
                    if key in {"at_sample", "start_sample", "end_sample"} and value is not None
                    else value
                    for key, value in event.items()
                }
                for event in events
            ),
            key=lambda event: event["at_sample"],
        )
        self.index = 0

    async def push(self, pcm: np.ndarray, capture_sample: int):
        if capture_sample != self.received_samples:
            raise ValueError("ASR capture sequence gap or duplicate")
        self.received_samples += len(pcm)
        while self.index < len(self.script):
            item = self.script[self.index]
            if item["at_sample"] > self.received_samples:
                break
            await self.queue.put(
                ASREvent(
                    kind=item.get("kind", "word"),
                    observed_ns=time.monotonic_ns(),
                    text=item.get("text", ""),
                    start_sample=item.get("start_sample"),
                    end_sample=item.get("end_sample"),
                    probabilities=tuple(item.get("probabilities", [])),
                )
            )
            self.index += 1

    async def events(self) -> AsyncIterator[ASREvent]:
        while (event := await self.queue.get()) is not None:
            yield event

    async def request_flush(self, boundary_sample: int) -> bool:
        return False

    async def finish(self):
        await self.queue.put(None)

    async def close(self):
        pass
