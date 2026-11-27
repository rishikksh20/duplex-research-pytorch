"""Local PortAudio full-duplex harness. Use headphones: this path has no AEC."""

import asyncio
import queue
import threading

from core.utils.audio import Framer, Resampler


class LocalAudio:
    def __init__(self, config, device=None):
        self.config = config
        self.device = device
        self.output: queue.Queue = queue.Queue(
            max(1, config.buffers.audio_max_ms // config.runtime.audio_ms)
        )
        self.input: queue.Queue = queue.Queue(config.runtime.queue_size)
        self.active_gen = 0
        self.paused = False
        self.lock = threading.Lock()
        self.stream = None
        self.input_stream = None
        self.error = None
        self.stop_event = asyncio.Event()
        self.rate = config.audio.wire_hz
        self.rendered_packets = 0
        self.inflight = {}

    async def start(self, notify):
        self.notify = notify
        self.loop = asyncio.get_running_loop()

    def enqueue(self, packet):
        with self.lock:
            if packet.gen_id != self.active_gen:
                raise ValueError("Stale PCM rejected at local playback boundary")
            self.output.put_nowait(packet)

    def pause(self):
        with self.lock:
            self.paused = True

    def resume(self):
        with self.lock:
            self.paused = False

    def flush(self, next_gen):
        with self.lock:
            self.active_gen = next_gen
            self.paused = False
            while not self.output.empty():
                self.output.get_nowait()
            return {(packet.gen_id, packet.segment_id) for packet in self.inflight.values()}

    def _ack(self, packet):
        with self.lock:
            self.inflight.pop(packet.sequence, None)
        if not self.stop_event.is_set():
            self.rendered_packets += 1
            # Only one packet per callback; task population is bounded by device latency.
            task = self.loop.create_task(self.notify("played", packet))
            task.add_done_callback(self._notification_done)

    def _notification_done(self, task):
        if not task.cancelled() and task.exception():
            self.error = task.exception()
            self.stop_event.set()

    async def run(self, engine, duration_s=None):
        import sounddevice as sd

        if self.config.audio.aec != "none":
            raise ValueError(
                "Native audio has no browser AEC; set audio.aec=none and use headphones"
            )
        native_hz = int(sd.query_devices(self.device, "input")["default_samplerate"])
        native_size = round(native_hz * self.config.runtime.audio_ms / 1000)
        wire_size = round(self.rate * self.config.runtime.audio_ms / 1000)
        capture_resampler = Resampler(native_hz, self.rate)
        capture_framer = Framer(wire_size)

        def capture(indata, frames, timing, status):
            if status:
                self.error = RuntimeError(
                    f"PortAudio xrun: {status}; capture continuity is unknown"
                )
                self.loop.call_soon_threadsafe(self.stop_event.set)
            try:
                self.input.put_nowait(indata[:, 0].copy())
            except queue.Full:
                self.error = RuntimeError(
                    "Capture queue overloaded; session stopped instead of dropping audio"
                )
                self.loop.call_soon_threadsafe(self.stop_event.set)

        def playback(outdata, frames, timing, status):
            if status:
                self.error = RuntimeError(f"PortAudio output xrun: {status}")
                self.loop.call_soon_threadsafe(self.stop_event.set)
            outdata.fill(0)
            # Callback performs no neural inference or disk I/O.
            with self.lock:
                if self.paused:
                    return
                try:
                    packet = self.output.get_nowait()
                except queue.Empty:
                    return
                if packet.gen_id != self.active_gen:
                    return
                outdata[:, 0] = packet.pcm
                self.inflight[packet.sequence] = packet
                delay = max(0, timing.outputBufferDacTime - timing.currentTime)
                self.loop.call_soon_threadsafe(
                    self.loop.call_later, delay + len(packet.pcm) / self.rate, self._ack, packet
                )

        # Separate streams allow native-rate capture resampling outside the callback.
        # Output requests the wire rate from PortAudio, preserving exact packet ACKs.
        sd.check_output_settings(device=self.device, samplerate=self.rate, channels=1)
        self.input_stream = sd.InputStream(
            device=self.device,
            samplerate=native_hz,
            blocksize=native_size,
            channels=1,
            dtype="float32",
            callback=capture,
        )
        self.stream = sd.OutputStream(
            device=self.device,
            samplerate=self.rate,
            blocksize=wire_size,
            channels=1,
            dtype="float32",
            callback=playback,
        )
        sample = 0
        start = self.loop.time()
        engine.trace.write(
            "local_audio",
            native_hz=native_hz,
            wire_hz=self.rate,
            aec=False,
            acknowledgement="estimated DAC end",
        )
        with self.input_stream, self.stream:
            while not self.stop_event.is_set() and not engine.failed.is_set():
                if duration_s and self.loop.time() - start >= duration_s:
                    break
                try:
                    block = self.input.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.005)
                    continue
                for frame in capture_framer.push(capture_resampler.push(block)):
                    await engine.push_audio(frame, sample)
                    sample += len(frame)
        if self.error:
            raise self.error
        if engine.error:
            raise RuntimeError("Duplex engine failed") from engine.error

    async def close(self):
        self.stop_event.set()
        if self.stream:
            self.stream.close()
        if self.input_stream:
            self.input_stream.close()
