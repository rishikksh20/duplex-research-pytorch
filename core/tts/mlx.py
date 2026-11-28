"""Experimental native MLX-Audio Pocket adapter with isolated phrase state."""

import asyncio

import numpy as np

from core.config import TTSConfig
from core.interfaces import Capabilities
from core.utils.platforms import validate_mlx
from core.utils.workers import StreamWorker


class MLXPocketTTS:
    def __init__(self, config: TTSConfig, capacity=4, timeout_s=5):
        self.config = config
        self.capabilities = Capabilities(cancel=True, device="mlx")
        self.worker = StreamWorker(capacity, timeout_s)
        self.sample_rate = 24000

    def _load(self):
        validate_mlx()
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        self.model = load_model(self.config.checkpoint_path or self.config.id)
        self.model.eval()
        self.model.freeze()
        mx.eval(self.model.parameters())
        self.sample_rate = self.model.sample_rate
        if self.sample_rate != 24000:
            raise ValueError("Selected Pocket checkpoint must produce 24 kHz audio")
        self.runtime_details = {"device": "mlx", "model": self.config.id, "experimental": True}

    async def start(self):
        await asyncio.to_thread(self._load)

    async def stream(self, phrase, gen_id):
        def produce(publish, stop):
            chunks = self.model.generate(
                text=phrase,
                voice=self.config.voice,
                stream=True,
                streaming_interval=0.08,
                verbose=False,
            )
            try:
                for chunk in chunks:
                    if stop.is_set():
                        break
                    publish(np.asarray(chunk.audio, dtype=np.float32).reshape(-1))
            finally:
                chunks.close()

        async for pcm in self.worker.stream(gen_id, produce):
            yield pcm

    async def cancel(self, gen_id):
        self.worker.cancel(gen_id)

    async def close(self):
        await self.worker.close()
        self.model = None
