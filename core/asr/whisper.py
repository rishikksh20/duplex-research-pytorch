"""Local phrase-buffered Whisper demo ASR, with bounded continuous capture."""

import asyncio
import queue
import time

import numpy as np

from core.config import ASRConfig
from core.interfaces import ASREvent, Capabilities
from core.utils.audio import Resampler, mono_float
from core.utils.platforms import resolve_torch_dtype
from core.utils.workers import StreamWorker


class WhisperASR:
    def __init__(self, config: ASRConfig, capacity=128, timeout_s=5):
        self.config = config
        self.capabilities = Capabilities(device=config.device)
        self.input = queue.Queue(capacity)
        self.queue = asyncio.Queue(capacity)
        self.worker = StreamWorker(4, timeout_s)
        self.received_samples = 0
        self.finished = False
        self.task = None
        self.error = None

    def _load(self):
        checkpoint = self.config.checkpoint_path or self.config.id
        if self.config.provider == "mlx_whisper":
            from core.utils.platforms import validate_mlx

            validate_mlx()
            import mlx.core as mx
            from mlx_whisper.transcribe import ModelHolder

            self.model = ModelHolder.get_model(checkpoint, mx.float16)
            self.model.eval()
            self.model.freeze()
            device, dtype = "mlx", "float16"
        else:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            dtype = resolve_torch_dtype(torch, "auto", self.config.device)
            self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            self.model = (
                AutoModelForSpeechSeq2Seq.from_pretrained(
                    checkpoint, torch_dtype=getattr(torch, dtype), local_files_only=True
                )
                .to(self.config.device)
                .eval()
                .requires_grad_(False)
            )
            device = str(self.model.device)
        self.dtype = dtype
        self.runtime_details = {
            "device": device,
            "dtype": dtype,
            "model": self.config.id,
            "revision": self.config.revision,
            "recognition": "phrase_buffered",
            "word_alignment": False,
            "semantic_vad": False,
        }

    async def start(self):
        await asyncio.to_thread(self._load)
        self.task = asyncio.create_task(self._receive(), name="local-whisper-asr")

    def _transcribe(self, pcm, stop):
        audio = Resampler(24000, 16000).push(pcm, last=True)
        checkpoint = self.config.checkpoint_path or self.config.id
        if self.config.provider == "mlx_whisper":
            import mlx_whisper

            return mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=checkpoint,
                language="en",
                temperature=0.0,
                condition_on_previous_text=False,
                verbose=None,
                sample_len=160,
            )["text"].strip()
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop.is_set()

        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        inputs = inputs.to(device=self.config.device, dtype=getattr(torch, self.dtype))
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([Cancel()]),
            )
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    def _produce(self, publish, stop):
        frames, samples, silence, active = [], 0, 0, False
        batch_start = 0

        def emit():
            nonlocal frames, samples, silence, active, batch_start
            pcm = np.concatenate(frames)
            text = self._transcribe(pcm, stop) if active else ""
            metadata = {
                "audio_start_sample": batch_start,
                "audio_end_sample": batch_start + samples,
                "recognition": "phrase_buffered",
                "quiet_window": not active,
            }
            if not stop.is_set():
                # Window bounds describe the input, not fabricated word alignment.
                publish(
                    ASREvent(
                        "word" if text else "window",
                        time.monotonic_ns(),
                        text=text,
                        metadata=metadata,
                    )
                )
            batch_start += samples
            frames, samples, silence, active = [], 0, 0, False

        while not stop.is_set():
            try:
                frame = self.input.get(timeout=0.05)
            except queue.Empty:
                continue
            if frame is None:
                if frames:
                    emit()
                return
            frames.append(frame)
            samples += len(frame)
            voiced = float(np.sqrt(np.mean(frame * frame))) >= 0.004
            active |= voiced
            silence = 0 if voiced else silence + len(frame)
            # Account for quiet windows promptly so leading silence cannot use
            # the utterance budget and split a short question halfway through.
            if (
                samples >= int(self.config.window_s * 24000)
                or silence >= self.config.silence_ms * 24
            ):
                emit()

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
        if self.config.provider == "mlx_whisper" and getattr(self, "model", None) is not None:
            # Upstream caches one live model globally. Release our entry only after
            # its worker stops, so another session cannot inherit model state.
            from mlx_whisper.transcribe import ModelHolder

            if ModelHolder.model is self.model:
                ModelHolder.model = ModelHolder.model_path = None
        self.model = None
        self.processor = None
