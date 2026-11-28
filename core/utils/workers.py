"""Bounded sync-to-async model bridge with cooperative cancellation."""

import asyncio
import queue
import threading
from collections.abc import AsyncIterator, Callable


class WorkerStopped(Exception):
    pass


class StreamWorker:
    def __init__(self, capacity: int = 4, timeout_s: float = 5):
        self.capacity = capacity
        self.timeout_s = timeout_s
        self.lock = asyncio.Lock()
        self.stops: dict[int, threading.Event] = {}
        self.poisoned = False
        self.closed = False
        self.cancelled: set[int] = set()
        self.threads: dict[int, threading.Thread] = {}

    def cancel(self, gen_id: int) -> None:
        self.cancelled.add(gen_id)
        if len(self.cancelled) > 128:
            self.cancelled.remove(min(self.cancelled))
        if stop := self.stops.get(gen_id):
            stop.set()

    async def stream(self, gen_id: int, producer: Callable) -> AsyncIterator:
        async with self.lock:
            if self.closed:
                raise RuntimeError("Model worker is closed; start a new session")
            if gen_id in self.cancelled:
                return
            if self.poisoned:
                raise RuntimeError("Previous model worker failed to stop; restart the session")
            stop = threading.Event()
            self.stops[gen_id] = stop
            output: queue.Queue = queue.Queue(self.capacity)
            done = threading.Event()
            errors: list[BaseException] = []

            def publish(item):
                while not stop.is_set():
                    try:
                        output.put(item, timeout=0.05)
                        return
                    except queue.Full:
                        continue
                raise WorkerStopped

            def run():
                try:
                    producer(publish, stop)
                except WorkerStopped:
                    pass
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    done.set()

            thread = threading.Thread(target=run, name=f"model-{gen_id}", daemon=True)
            self.threads[gen_id] = thread
            thread.start()
            try:
                while not stop.is_set():
                    try:
                        item = output.get_nowait()
                    except queue.Empty:
                        if done.is_set():
                            break
                        await asyncio.sleep(0.005)
                    else:
                        yield item
                if errors:
                    raise errors[0]
            finally:
                stop.set()
                await asyncio.to_thread(thread.join, self.timeout_s)
                if thread.is_alive():
                    self.poisoned = True
                    raise RuntimeError(
                        "Model cancellation timed out; mutable state cannot be reused"
                    )
                self.stops.pop(gen_id, None)
                self.threads.pop(gen_id, None)

    async def close(self):
        self.closed = True
        for stop in self.stops.values():
            stop.set()
        for gen_id, thread in list(self.threads.items()):
            await asyncio.to_thread(thread.join, self.timeout_s)
            if thread.is_alive():
                self.poisoned = True
                raise RuntimeError("Model worker failed to stop; model state cannot be released")
            self.threads.pop(gen_id, None)
            self.stops.pop(gen_id, None)
