import asyncio
import copy

from core.config import TTSConfig
from core.interfaces import Capabilities
from core.utils.workers import StreamWorker


class PocketTTS:
    def __init__(self, config: TTSConfig, capacity: int = 4, timeout_s: float = 5):
        self.config = config
        self.capabilities = Capabilities(cancel=True)
        self.worker = StreamWorker(capacity, timeout_s)
        self.sample_rate = 24000

    async def start(self):
        await asyncio.to_thread(self._load)

    def _load(self):
        from pocket_tts import TTSModel

        kwargs = {"config": self.config.config_path} if self.config.config_path else {}
        self.model = TTSModel.load_model(**kwargs).eval().requires_grad_(False)
        if not self.model.has_voice_cloning:
            raise RuntimeError(
                "Pocket substituted another checkpoint after a load failure. "
                "Prepare an explicit local checkpoint config; automatic fallback is unsupported."
            )
        self.voice = self.model.get_state_for_audio_prompt(self.config.voice)
        self.sample_rate = self.model.sample_rate

    async def stream(self, phrase, gen_id):
        def produce(publish, stop):
            import torch

            # Voice state contains mutable decoder state; isolate every request.
            # Pocket creates a second generation thread. Its mutable caches must be
            # ordinary tensors: inference_mode is thread-local and does not reach
            # that thread. Frozen weights + no_grad preserve inference semantics.
            with torch.no_grad():
                chunks = self.model.generate_audio_stream(copy.deepcopy(self.voice), phrase)
                try:
                    for chunk in chunks:
                        if stop.is_set():
                            break
                        publish(chunk.detach().float().cpu().numpy().reshape(-1))
                finally:
                    chunks.close()

        async for pcm in self.worker.stream(gen_id, produce):
            yield pcm

    async def cancel(self, gen_id):
        self.worker.cancel(gen_id)

    async def close(self):
        await self.worker.close()
