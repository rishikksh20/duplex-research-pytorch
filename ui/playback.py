"""Browser playback credits and priority cancellation, independent of websocket I/O."""

import asyncio
import itertools
import time

from core.playback import Packet
from ui.protocol import encode_pcm


class Outbox:
    def __init__(self, capacity: int = 512):
        self.queue: asyncio.PriorityQueue = asyncio.PriorityQueue(capacity)
        self.counter = itertools.count()

    def emit(self, message: dict, priority: int = 5):
        self.queue.put_nowait((priority, next(self.counter), message))


class BrowserPlayback:
    acknowledges_flush = True
    acknowledges_consumption = True

    def __init__(self, outbox: Outbox, capacity: int = 12, rate: int = 24000):
        self.outbox = outbox
        self.capacity = capacity
        self.rate = rate
        self.active_gen = 0
        self.pending: dict[int, tuple[Packet, float]] = {}
        self.consumed_sequences: set[int] = set()
        self.last_render = None
        self.notify = None
        self.paused = False
        self.closed = False
        self.flush_generation = 0

    async def start(self, notify):
        self.notify = notify

    def enqueue(self, packet: Packet):
        if packet.gen_id != self.active_gen:
            raise ValueError("Stale PCM rejected before browser transmission")
        active = sum(
            item[0].gen_id == self.active_gen and seq not in self.consumed_sequences
            for seq, item in self.pending.items()
        )
        if active >= self.capacity or len(self.pending) >= self.capacity * 4:
            raise RuntimeError("Browser playback credits exhausted")
        self.pending[packet.sequence] = (packet, time.monotonic())
        self.outbox.emit(
            {
                "type": "audio",
                "version": 1,
                "gen_id": packet.gen_id,
                "segment_id": packet.segment_id,
                "seq": packet.sequence,
                "sample_rate": self.rate,
                "samples": len(packet.pcm),
                "last": packet.last,
                "input_timing": packet.input_timing,
                "pcm": encode_pcm(packet.pcm),
            },
            priority=2,
        )

    def pause(self):
        self.paused = True
        self.last_render = None
        self.outbox.emit(
            {"type": "control", "action": "pause", "gen_id": self.active_gen, "fade_ms": 40}, 0
        )

    def resume(self):
        if self.paused:
            now = time.monotonic()
            self.pending = {seq: (packet, now) for seq, (packet, _) in self.pending.items()}
        self.paused = False
        self.last_render = None
        self.outbox.emit(
            {"type": "control", "action": "resume", "gen_id": self.active_gen, "fade_ms": 40}, 0
        )

    def flush(self, next_gen):
        in_flight = {(item.gen_id, item.segment_id) for item, _ in self.pending.values()}
        self.active_gen = next_gen
        self.flush_generation = next_gen
        self.paused = False
        self.last_render = None
        if not self.closed:
            self.outbox.emit({"type": "control", "action": "flush", "gen_id": next_gen}, 0)
        return in_flight

    async def consumed(self, message):
        sequence = message.get("seq")
        entry = self.pending.get(sequence)
        if entry is None or entry[0].gen_id != message.get("gen_id"):
            raise ValueError("Consumption receipt does not identify a transmitted packet")
        if sequence in self.consumed_sequences:
            raise ValueError("Duplicate consumption receipt")
        first = min(
            seq
            for seq, item in self.pending.items()
            if item[0].gen_id == entry[0].gen_id and seq not in self.consumed_sequences
        )
        if sequence != first:
            raise ValueError("Consumption receipts must preserve audio order")
        packet = entry[0]
        self.consumed_sequences.add(sequence)
        await self.notify("consumed", packet)
        start, end, rate = (
            message.get(key) for key in ("render_start_frame", "render_frame", "render_sample_rate")
        )
        if (
            all(isinstance(value, int) for value in (start, end, rate))
            and (0 <= start <= end and 8000 <= rate <= 192000)
            and packet.gen_id == self.active_gen
        ):
            previous = self.last_render
            if previous and previous[:2] == (packet.gen_id, packet.segment_id):
                gap = max(0, start - previous[2]) / rate * 1000
                await self.notify(
                    "playback_timing",
                    {
                        "generation_id": packet.gen_id,
                        "segment_id": packet.segment_id,
                        "gap_ms": gap,
                        "render_start_frame": start,
                        "render_frame": end,
                        "render_sample_rate": rate,
                    },
                )
            self.last_render = (packet.gen_id, packet.segment_id, end)

    async def acknowledge(self, message):
        sequence = message.get("seq")
        entry = self.pending.get(sequence)
        if entry is None or entry[0].gen_id != message.get("gen_id"):
            raise ValueError("Playback ACK does not identify a transmitted packet")
        first = min(seq for seq, item in self.pending.items() if item[0].gen_id == entry[0].gen_id)
        if sequence != first:
            raise ValueError("Playback ACKs must preserve audio order")
        # Older clients can still combine consumption and confirmation in one ACK.
        if sequence not in self.consumed_sequences:
            await self.consumed(message)
        packet, _ = self.pending.pop(sequence)
        self.consumed_sequences.discard(sequence)
        await self.notify("played", packet)

    async def flushed(self, generation: int):
        if not isinstance(generation, int) or generation < 0 or generation > self.active_gen:
            raise ValueError("Unknown browser flush generation")
        # Older flush acknowledgements must never delete current/newer output.
        self.pending = {
            seq: entry for seq, entry in self.pending.items() if entry[0].gen_id >= generation
        }
        self.consumed_sequences.intersection_update(self.pending)
        await self.notify("playback_flushed", generation)

    async def watchdog(self, timeout_s=10):
        while True:
            await asyncio.sleep(0.25)
            if self.pending and not self.paused:
                oldest = min(start for _, start in self.pending.values())
                if time.monotonic() - oldest > timeout_s:
                    raise TimeoutError("Browser playback stopped acknowledging audio")

    async def close(self):
        self.closed = True
        self.pending.clear()
        self.consumed_sequences.clear()
