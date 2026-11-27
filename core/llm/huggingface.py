import asyncio

from core.config import LLMConfig
from core.interfaces import Capabilities
from core.utils.workers import StreamWorker


class HuggingFaceLLM:
    def __init__(self, config: LLMConfig, capacity: int = 4, timeout_s: float = 5):
        self.config = config
        self.capabilities = Capabilities(incremental_text=True, cancel=True, device=config.device)
        self.worker = StreamWorker(capacity, timeout_s)

    async def start(self):
        await asyncio.to_thread(self._load)

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; explicitly select a CPU profile instead")
        kwargs = dict(
            revision=self.config.revision,
            code_revision=self.config.revision,
            trust_remote_code=self.config.trust_remote_code,
            local_files_only=self.config.local_files_only,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.id, **kwargs)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.config.id, torch_dtype=getattr(torch, self.config.dtype), **kwargs
            )
            .to(self.config.device)
            .eval()
            .requires_grad_(False)
        )

    async def stream(self, messages, gen_id, max_tokens):
        def produce(publish, stop):
            import torch
            from transformers import StoppingCriteria, StoppingCriteriaList, TextStreamer

            class Cancel(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return stop.is_set()

            class Streamer(TextStreamer):
                def on_finalized_text(self, text, stream_end=False):
                    if text:
                        publish(text)

            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
            max_new = min(max_tokens, self.config.max_new_tokens)
            if inputs["input_ids"].shape[-1] + max_new > self.config.context:
                raise ValueError("Context budget exceeded; shorten history or increase context")
            kwargs = dict(
                max_new_tokens=max_new,
                do_sample=self.config.temperature > 0,
                streamer=Streamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True),
                stopping_criteria=StoppingCriteriaList([Cancel()]),
                pad_token_id=self.tokenizer.eos_token_id,
            )
            if self.config.temperature > 0:
                kwargs["temperature"] = self.config.temperature
            with torch.inference_mode():
                self.model.generate(**inputs, **kwargs)

        async for text in self.worker.stream(gen_id, produce):
            yield text

    async def cancel(self, gen_id):
        self.worker.cancel(gen_id)

    async def close(self):
        await self.worker.close()
