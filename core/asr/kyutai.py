"""Kyutai Rust/Candle MessagePack protocol, without fabricated confidences."""

import asyncio
import contextlib
import math
import os
import time

import msgpack
import numpy as np
from websockets.asyncio.client import connect

from core.config import ASRConfig
from core.interfaces import ASREvent, Capabilities
from core.utils.audio import Framer, mono_float


class KyutaiASR:
    def __init__(self, config: ASRConfig, queue_size: int = 128):
        self.config = config
        self.capabilities = Capabilities(
            incremental_text=True, word_alignment=True, device=config.device
        )
        self.queue: asyncio.Queue = asyncio.Queue(queue_size)
        self.framer = Framer(1920)
        self.received_samples = 0
        self.sent_samples = 0
        self.virtual_padding_samples = 0
        self.epoch = 0
        self.socket = None
        self.receiver = None
        self.process = None
        self.markers: dict[int, asyncio.Future] = {}
        self.finished = False
        self.runtime_details = {
            "requested_device": config.device,
            "device_source": "external_worker_configuration",
            "device_verified": False,
        }

    async def start(self):
        token = os.environ.get(self.config.api_key_env)
        if not token:
            raise ValueError(
                f"Set {self.config.api_key_env}; credentials are never saved in configs"
            )
        if self.config.worker.command:
            self.process = await asyncio.create_subprocess_exec(*self.config.worker.command)
        deadline = time.monotonic() + (
            self.config.worker.startup_timeout_s if self.process else self.config.connect_timeout_s
        )
        try:
            while True:
                try:
                    self.socket = await connect(
                        self.config.url,
                        additional_headers={"kyutai-api-key": token},
                        open_timeout=self.config.connect_timeout_s,
                        max_queue=self.queue.maxsize,
                        max_size=2**20,
                    )
                    break
                except OSError:
                    if self.process is None or time.monotonic() >= deadline:
                        raise
                    if self.process.returncode is not None:
                        raise RuntimeError("Kyutai worker exited during startup") from None
                    await asyncio.sleep(0.2)
            self.receiver = asyncio.create_task(self._receive(), name="kyutai-receiver")
        except BaseException:
            await self.close()
            raise

    async def push(self, pcm: np.ndarray, capture_sample: int):
        if self.finished:
            raise RuntimeError("ASR input is already finished")
        pcm = mono_float(pcm)
        if capture_sample != self.received_samples:
            raise ValueError("Capture gap/duplicate; reconnect requires a new session/stream epoch")
        self.received_samples += len(pcm)
        for frame in self.framer.push(pcm):
            await self._send_audio(frame)

    async def _send_audio(self, frame):
        await self.socket.send(
            msgpack.packb(
                {"type": "Audio", "pcm": frame.tolist()}, use_bin_type=True, use_single_float=True
            )
        )
        self.sent_samples += len(frame)

    def normalize(self, data: dict, observed_ns: int) -> ASREvent:
        kind = data.get("type")
        if kind == "Error":
            raise RuntimeError(f"Kyutai worker error: {data.get('message', 'unspecified error')}")
        common = {"observed_ns": observed_ns, "epoch": self.epoch}
        if kind == "Word":
            return ASREvent(
                "word",
                text=str(data["text"]),
                start_sample=round(float(data["start_time"]) * 24000),
                **common,
            )
        if kind == "EndWord":
            return ASREvent(
                "end_word", end_sample=round(float(data["stop_time"]) * 24000), **common
            )
        if kind == "Step":
            raw = data.get("prs") or []
            probabilities = tuple(float(value) for value in raw)
            valid = len(probabilities) == 4 and all(
                math.isfinite(value) and 0 <= value <= 1 for value in probabilities
            )
            self.capabilities = Capabilities(
                incremental_text=True,
                word_alignment=True,
                semantic_vad=valid,
                device=self.config.device,
            )
            return ASREvent(
                "semantic_vad",
                probabilities=probabilities if valid else (),
                metadata={"valid": valid, "server_step": data.get("step")},
                **common,
            )
        if kind == "Marker":
            return ASREvent("marker", metadata={"id": data.get("id")}, **common)
        return ASREvent("protocol", metadata={"type": kind}, **common)

    async def _receive(self):
        try:
            async for raw in self.socket:
                event = self.normalize(msgpack.unpackb(raw, raw=False), time.monotonic_ns())
                if event.kind == "marker":
                    future = self.markers.get(event.metadata["id"])
                    if future and not future.done():
                        future.set_result(True)
                await self.queue.put(event)
            if not self.finished:
                raise ConnectionError("Kyutai disconnected; start a new stream epoch explicitly")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.queue.put(exc)
        finally:
            await self.queue.put(None)

    async def events(self):
        while (event := await self.queue.get()) is not None:
            if isinstance(event, Exception):
                raise event
            yield event

    async def request_flush(self, boundary_sample: int) -> bool:
        # File drain is deliberately distinct from an unsupported live flush.
        return False

    async def finish(self):
        """Drain once at EOF; real capture is never replaced with virtual silence."""
        if self.finished or not self.socket:
            return
        self.finished = True
        frame, pad = self.framer.finish()
        if frame is not None:
            await self._send_audio(frame)
            self.virtual_padding_samples += pad
        marker = 1
        future = asyncio.get_running_loop().create_future()
        self.markers[marker] = future
        await self.socket.send(msgpack.packb({"type": "Marker", "id": marker}))
        # Padding is solely EOF tail context, tracked separately from capture.
        count = math.ceil((self.config.nominal_delay_ms + 1000) / 80)
        try:
            for _ in range(count):
                if future.done():
                    break
                await self._send_audio(np.zeros(1920, dtype=np.float32))
                self.virtual_padding_samples += 1920
                await asyncio.sleep(0)
            await asyncio.wait_for(future, self.config.flush.timeout_ms / 1000 + 2)
        finally:
            self.markers.pop(marker, None)

    async def close(self):
        # Receiver teardown must not wait on a full queue whose consumer has stopped.
        while not self.queue.empty():
            self.queue.get_nowait()
        if self.socket:
            await self.socket.close()
        if self.receiver:
            self.receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.receiver
        if self.process and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()
