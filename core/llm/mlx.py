"""MLX-LM text streaming; CPU/CUDA use the separate frozen Torch adapter."""

import asyncio

from core.config import LLMConfig
from core.interfaces import Capabilities
from core.policy.context import fit_conversation
from core.utils.platforms import validate_mlx
from core.utils.workers import StreamWorker


class MLXLLM:
    def __init__(self, config: LLMConfig, capacity=4, timeout_s=5):
        self.config = config
        self.capabilities = Capabilities(incremental_text=True, cancel=True, device="mlx")
        self.worker = StreamWorker(capacity, timeout_s)

    def _load(self):
        validate_mlx()
        import mlx.core as mx
        from mlx_lm import load

        self.model, self.tokenizer = load(self.config.checkpoint_path or self.config.id)
        self.model.eval()
        self.model.freeze()
        mx.eval(self.model.parameters())
        self.runtime_details = {
            "device": "mlx",
            "model": self.config.id,
            "revision": self.config.revision,
        }

    async def start(self):
        await asyncio.to_thread(self._load)

    async def stream(self, messages, gen_id, max_tokens):
        def produce(publish, stop):
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler

            budget = min(max_tokens, self.config.max_new_tokens)
            tokens, report = fit_conversation(
                messages,
                lambda turns: self.tokenizer.apply_chat_template(
                    turns,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=self.config.enable_thinking,
                ),
                len,
                self.config.context,
                budget,
            )
            publish({"generation_id": gen_id, **report})
            chunks = stream_generate(
                self.model,
                self.tokenizer,
                tokens,
                max_tokens=budget,
                sampler=make_sampler(temp=self.config.temperature),
            )
            try:
                for chunk in chunks:
                    if stop.is_set():
                        break
                    if chunk.text:
                        publish(chunk.text)
            finally:
                chunks.close()

        async for text in self.worker.stream(gen_id, produce):
            if isinstance(text, dict):
                self.context_report = text
            else:
                yield text

    async def cancel(self, gen_id):
        self.worker.cancel(gen_id)

    async def close(self):
        await self.worker.close()
        self.model = self.tokenizer = None
