import asyncio
import copy
import inspect

from core.config import TTSConfig
from core.interfaces import Capabilities
from core.utils.platforms import validate_torch_device
from core.utils.tensors import move_tensors
from core.utils.workers import StreamWorker, WorkerStopped


def validate_pocket_device(torch, device: str):
    validate_torch_device(torch, device)
    if device.startswith("cuda"):
        index = int(device.split(":", 1)[1]) if ":" in device else torch.cuda.current_device()
        # The pinned Pocket backend drops CUDA indices in its device properties.
        # Its internal threads then allocate scratch tensors on logical GPU 0.
        if index != 0 or torch.cuda.current_device() != 0:
            raise RuntimeError(
                "Pinned Pocket supports logical cuda:0 only. Set CUDA_VISIBLE_DEVICES "
                "before starting Python to choose its physical GPU, then use cuda:0."
            )


class PocketTTS:
    def __init__(self, config: TTSConfig, capacity: int = 4, timeout_s: float = 5):
        self.config = config
        self.capabilities = Capabilities(cancel=True, device=config.device)
        self.worker = StreamWorker(capacity, timeout_s)
        self.sample_rate = 24000

    async def start(self):
        await asyncio.to_thread(self._load)

    def _load(self):
        if self.config.device != "cpu":
            import torch

            validate_pocket_device(torch, self.config.device)
        from pocket_tts import TTSModel

        kwargs = {"config": self.config.config_path} if self.config.config_path else {}
        self.model = TTSModel.load_model(**kwargs).eval().requires_grad_(False)
        if not self.model.has_voice_cloning:
            raise RuntimeError(
                "Pocket substituted another checkpoint after a load failure. "
                "Prepare an explicit local checkpoint config; automatic fallback is unsupported."
            )
        # Move weights before importing the voice cache: Pocket restores cache tensors
        # onto model.device. Moving only weights after voice loading mixes devices.
        if self.config.device != "cpu":
            self.model.to(self.config.device)
        self.voice = self.model.get_state_for_audio_prompt(self.config.voice)
        if self.config.device != "cpu":
            # Pocket 1.1.1 restores exported voice tensors on CPU even for a CUDA
            # model. Newer releases map them already; normalize both paths here.
            self.voice = move_tensors(self.voice, self.config.device)
        self.sample_rate = self.model.sample_rate
        self.stream_parameters = inspect.signature(self.model.generate_audio_stream).parameters
        actual_device = str(next(self.model.parameters()).device)
        self.capabilities = Capabilities(cancel=True, device=actual_device)
        self.runtime_details = {
            "requested_device": self.config.device,
            "device": actual_device,
            "producer_cancellation": "stop" in self.stream_parameters,
            "cancellation_teardown": "native_stop"
            if "stop" in self.stream_parameters
            else "drain_phrase",
            "cuda_experimental": self.config.device.startswith("cuda"),
        }

    async def stream(self, phrase, gen_id):
        def produce(publish, stop):
            import torch

            # Voice state contains mutable decoder state; isolate every request.
            # Pocket creates a second generation thread. Its mutable caches must be
            # ordinary tensors: inference_mode is thread-local and does not reach
            # that thread. Frozen weights + no_grad preserve inference semantics.
            with torch.no_grad():
                parameters = getattr(self, "stream_parameters", {})
                kwargs = {}
                if "stop" in parameters:
                    kwargs["stop"] = stop
                if "copy_state" in parameters:
                    kwargs["copy_state"] = False  # One isolated copy, not two GPU cache copies.
                chunks = self.model.generate_audio_stream(
                    copy.deepcopy(self.voice), phrase, **kwargs
                )
                try:
                    for chunk in chunks:
                        if stop.is_set():
                            # Pinned Pocket has internal decoder/generation threads
                            # and is not thread-safe. Finish/discard this bounded
                            # phrase before the shared instance handles a new one.
                            continue
                        try:
                            publish(chunk.detach().float().cpu().numpy().reshape(-1))
                        except WorkerStopped:
                            continue
                finally:
                    chunks.close()

        async for pcm in self.worker.stream(gen_id, produce):
            yield pcm

    async def cancel(self, gen_id):
        self.worker.cancel(gen_id)

    async def close(self):
        await self.worker.close()
        self.model = self.voice = None
