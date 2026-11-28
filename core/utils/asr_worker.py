"""Session-owned bounded capture bridge for local ASR workers."""

import asyncio
import queue

from core.interfaces import Capabilities
from core.utils.audio import mono_float
from core.utils.workers import StreamWorker


class QueuedASR:
    def __init__(self, config, capacity=128, timeout_s=5):
        self.config = config
        self.capabilities = Capabilities(device=config.device)
        self.input = queue.Queue(capacity)
        self.queue = asyncio.Queue(capacity)
        self.worker = StreamWorker(4, timeout_s)
        self.received_samples = 0
        self.finished = False
        self.task = None
        self.error = None

    async def start(self):
        await asyncio.to_thread(self._load)
        self.task = asyncio.create_task(self._receive(), name=f"{self.config.provider}-asr")

    async def _receive(self):
        try:
            async for event in self.worker.stream(-1, self._produce):
                await self.queue.put(event)
        except Exception as exc:
            self.error = exc
            await self.queue.put(exc)
        finally:
            await self.queue.put(None)

    async def _put(self, frame):
        while True:
            if self.error:
                raise self.error
            if self.task and self.task.done():
                raise RuntimeError("ASR worker has stopped; start a new session")
            try:
                self.input.put_nowait(frame)
                return
            except queue.Full:
                await asyncio.sleep(0.005)

    async def push(self, pcm, capture_sample):
        if self.finished:
            raise RuntimeError("ASR input is already finished")
        if capture_sample != self.received_samples:
            raise ValueError("ASR capture gap or duplicate")
        pcm = mono_float(pcm).copy()
        await self._put(pcm)
        self.received_samples += len(pcm)

    async def events(self):
        while (event := await self.queue.get()) is not None:
            if isinstance(event, Exception):
                raise event
            yield event

    async def request_flush(self, boundary_sample):
        return False

    async def finish(self):
        if not self.finished:
            self.finished = True
            await self._put(None)
            if self.task:
                await self.task

    async def close(self):
        self.finished = True
        self.worker.cancel(-1)
        while not self.queue.empty():
            self.queue.get_nowait()
        if self.task:
            self.task.cancel()
            results = await asyncio.gather(self.task, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    raise result
        await self.worker.close()
        if self.worker.poisoned:
            raise RuntimeError("ASR worker failed to stop; restart the session")
