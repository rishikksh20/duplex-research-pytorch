"""Cancellable packet sinks. ACKs describe rendered samples, not server sends."""

import asyncio
import contextlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Packet:
    gen_id: int
    segment_id: int
    sequence: int
    pcm: np.ndarray
    last: bool = False
    input_timing: dict | None = None


class SimulatedPlayback:
    """Real-time playout simulator with an explicit one-packet render boundary."""

    def __init__(self, capacity: int = 12, rate: int = 24000):
        self.queue: asyncio.Queue = asyncio.Queue(capacity)
        self.rate = rate
        self.active_gen = 0
        self.paused = False
        self.notify = None
        self.task = None
        self.rendered_packets = 0
        self.current_packet = None

    async def start(self, notify):
        self.notify = notify
        self.task = asyncio.create_task(self._run(), name="simulated-playback")

    def enqueue(self, packet: Packet):
        if packet.gen_id != self.active_gen:
            raise ValueError("Stale packet rejected at playback boundary")
        self.queue.put_nowait(packet)

    async def _run(self):
        while True:
            if self.paused:
                await asyncio.sleep(0.005)
                continue
            try:
                packet = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.005)
                continue
            if packet.gen_id != self.active_gen:
                continue
            # Once rendered, a packet cannot be recalled by a later flush.
            self.current_packet = packet
            await asyncio.sleep(len(packet.pcm) / self.rate)
            self.rendered_packets += 1
            await self.notify("played", packet)
            self.current_packet = None

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def flush(self, next_gen: int):
        self.active_gen = next_gen
        self.paused = False
        while not self.queue.empty():
            self.queue.get_nowait()
        return (
            {(self.current_packet.gen_id, self.current_packet.segment_id)}
            if self.current_packet
            else set()
        )

    async def close(self):
        if self.task:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
