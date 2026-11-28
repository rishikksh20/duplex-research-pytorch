"""Native cache-aware Nemotron RNN-T; no NeMo service or API credentials."""

import queue
import time

import numpy as np

from core.interfaces import ASREvent, Capabilities
from core.utils.asr_worker import QueuedASR
from core.utils.audio import Resampler
from core.utils.platforms import resolve_torch_dtype


class MelChunks:
    """Fixed STFT windows with persistent overlap, including the left boundary.

    Unlike independently padded PCM packets, these reproduce the same mel frames
    as a centered whole-stream STFT. Only feature-window overlap is recomputed.
    The first encoder call takes 1+8*lookahead frames; later calls take
    8*(1+lookahead). No captured sample is omitted at either boundary.
    """

    def __init__(self, processor):
        self.processor = processor
        extractor = processor.feature_extractor
        self.fft = extractor.n_fft
        self.hop = extractor.hop_length
        self.first = True
        self.frames = 0
        self.buffer = np.zeros(self.fft // 2, dtype=np.float32)

    @property
    def required_frames(self):
        return (
            self.processor.num_mel_frames_first_audio_chunk
            if self.first
            else self.processor.num_mel_frames_per_audio_chunk
        )

    @property
    def required_samples(self):
        return self.fft + (self.required_frames - 1) * self.hop

    @property
    def next_end_sample(self):
        return (self.frames + self.required_frames - 1) * self.hop + self.fft // 2

    def append(self, pcm):
        self.buffer = np.concatenate((self.buffer, pcm))

    def pop(self):
        if len(self.buffer) < self.required_samples:
            return None
        count = self.required_frames
        raw = self.buffer[: self.required_samples]
        features = self.processor(
            raw,
            sampling_rate=16000,
            is_streaming=True,
            is_first_audio_chunk=False,
            return_tensors="pt",
        ).input_features
        if features.shape[1] != count:
            raise RuntimeError("Nemotron feature/chunk contract changed; refusing incorrect frames")
        self.buffer = self.buffer[count * self.hop :].copy()
        self.frames += count
        self.first = False
        return features


class DecodedWords:
    """Hold unfinished subwords; only a real lexical boundary or quiet/EOF closes one."""

    def __init__(self, emit):
        self.emit = emit
        self.pending = ""
        self.metadata = {}

    def feed(self, text, metadata):
        for char in text:
            if char.isspace():
                self.flush()
            else:
                self.pending += char
                self.metadata = metadata
                if len(self.pending) > 256:
                    raise RuntimeError("ASR unfinished-word budget exceeded")

    def flush(self):
        if self.pending:
            metadata = {
                **self.metadata,
                "punctuation_only": all(c in ".,!?;:)]}" for c in self.pending),
            }
            self.emit(ASREvent("word", time.monotonic_ns(), text=self.pending, metadata=metadata))
            self.pending = ""


class NemotronASR(QueuedASR):
    def _load(self):
        import torch
        from transformers import AutoModelForRNNT, AutoProcessor

        if not (self.config.device == "cpu" or self.config.device.startswith("cuda")):
            raise ValueError("Native Nemotron ASR supports CPU/CUDA; MLX is not this backend")
        if self.config.semantic_vad.enabled:
            raise ValueError("Nemotron has no semantic-VAD heads; set semantic_vad.enabled=false")
        dtype = resolve_torch_dtype(torch, "auto", self.config.device)
        checkpoint = self.config.checkpoint_path or self.config.id
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.lookahead = self.config.streaming_chunk_ms // 80 - 1
        self.processor.set_num_lookahead_tokens(self.lookahead)
        if self.processor.feature_extractor.sampling_rate != 16000:
            raise ValueError("This Nemotron adapter requires the verified 16 kHz frontend")
        self.model = (
            AutoModelForRNNT.from_pretrained(
                checkpoint,
                dtype=getattr(torch, dtype),
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .to(self.config.device)
            .eval()
            .requires_grad_(False)
        )
        if self.model.config.model_type != "nemotron_asr_streaming":
            raise ValueError("Selected checkpoint is not Nemotron streaming RNN-T")
        self.capabilities = Capabilities(incremental_text=True, device=str(self.model.device))
        self.runtime_details = {
            "device": str(self.model.device),
            "dtype": dtype,
            "model": self.config.id,
            "revision": self.config.revision,
            "recognition": "cache_aware_streaming",
            "chunk_ms": self.processor.streaming_latency_ms,
            "word_alignment": False,
            "semantic_vad": False,
            "live_flush": False,
        }

    def _produce(self, publish, stop):
        import torch
        from tokenizers.decoders import DecodeStream
        from transformers.models.nemotron_asr_streaming.generation_nemotron_asr_streaming import (
            NemotronAsrStreamingRNNTDecoderCache,
        )

        chunks = MelChunks(self.processor)
        resampler = Resampler(24000, 16000)
        words = DecodedWords(publish)
        decoder = NemotronAsrStreamingRNNTDecoderCache(self.model.config)
        decoder_text = DecodeStream(skip_special_tokens=True)
        previous = torch.full(
            (1, 1), self.model.config.blank_token_id, device=self.model.device, dtype=torch.long
        )
        cache = padding = None
        captured = quiet = emitted = encoder_frame = 0
        source_end = 0
        last_progress = None
        self.virtual_padding_samples = 0

        def decode_available():
            nonlocal cache, padding, previous, emitted, encoder_frame, source_end
            while not stop.is_set():
                end_sample = chunks.next_end_sample
                features = chunks.pop()
                if features is None:
                    return
                features = features.to(self.model.device, self.model.dtype)
                encoded = self.model.get_audio_features(
                    features,
                    cache=cache,
                    padding_cache=padding,
                    use_cache=True,
                    output_attention_mask=False,
                    num_lookahead_tokens=self.lookahead,
                )
                cache, padding = encoded.cache, encoded.padding_cache
                source_end = min(captured, end_sample * 3 // 2)
                for frame in encoded.pooler_output.unbind(dim=1):
                    # Greedy RNN-T: blank advances audio, nonblank advances text.
                    # Retain only this encoder chunk and a fixed-size LSTM state.
                    for _ in range(self.model.max_symbols_per_step):
                        if stop.is_set():
                            return
                        predicted = self.model.decoder(previous, cache=decoder)
                        logits = self.model.joint(predicted, frame[:, None, :])
                        previous = logits[:, -1].argmax(dim=-1, keepdim=True)
                        token = int(previous.item())
                        if token == self.model.config.blank_token_id:
                            break
                        emitted += 1
                        if emitted > 16000:
                            raise RuntimeError("ASR decoded-token budget exceeded; restart session")
                        piece = decoder_text.step(self.processor.tokenizer._tokenizer, token)
                        if piece:
                            words.feed(
                                piece,
                                {
                                    "recognition": "cache_aware_streaming",
                                    "emission_frame": encoder_frame,
                                    # Input-prefix provenance, not word alignment or confidence.
                                    "audio_end_sample": source_end,
                                },
                            )
                    encoder_frame += 1

        # Inference mode is thread local; enter it inside the producer thread.
        with torch.inference_mode():
            self.model.decoder.lstm.flatten_parameters()
            while not stop.is_set():
                try:
                    pcm = self.input.get(timeout=0.05)
                except queue.Empty:
                    continue
                if pcm is None:
                    chunks.append(resampler.push(np.empty(0, dtype=np.float32), last=True))
                    # EOF drain only. These zeros never count as captured microphone audio.
                    tail = 16000 + self.config.streaming_chunk_ms * 16
                    chunks.append(np.zeros(tail, dtype=np.float32))
                    self.virtual_padding_samples = tail * 3 // 2
                    decode_available()
                    words.flush()
                    publish(
                        ASREvent(
                            "progress",
                            time.monotonic_ns(),
                            metadata={
                                "audio_end_sample": captured,
                                "pending_word": False,
                            },
                        )
                    )
                    publish(
                        ASREvent(
                            "window",
                            time.monotonic_ns(),
                            metadata={
                                "audio_end_sample": captured,
                                "eof": True,
                                "virtual_padding_samples": self.virtual_padding_samples,
                            },
                        )
                    )
                    return
                captured += len(pcm)
                quiet = quiet + len(pcm) if float(np.sqrt(np.mean(pcm * pcm))) < 0.004 else 0
                chunks.append(resampler.push(pcm))
                decode_available()
                if quiet >= self.config.silence_ms * 24:
                    words.flush()
                progress = (source_end, bool(words.pending))
                if progress != last_progress:
                    publish(
                        ASREvent(
                            "progress",
                            time.monotonic_ns(),
                            metadata={
                                "audio_end_sample": source_end,
                                "pending_word": bool(words.pending),
                            },
                        )
                    )
                    last_progress = progress

    async def close(self):
        await super().close()
        self.model = self.processor = None
