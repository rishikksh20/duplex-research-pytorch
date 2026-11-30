import asyncio

from core.config import LLMConfig
from core.interfaces import Capabilities
from core.policy.context import fit_conversation
from core.utils.platforms import resolve_torch_dtype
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

        self.resolved_dtype = resolve_torch_dtype(torch, self.config.dtype, self.config.device)
        kwargs = dict(
            revision=self.config.revision,
            code_revision=self.config.revision,
            trust_remote_code=self.config.trust_remote_code,
            local_files_only=self.config.local_files_only,
        )
        checkpoint = self.config.checkpoint_path or self.config.id
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
        model_kwargs = {"attn_implementation": self.config.attn_implementation}
        if self.config.attn_implementation is None:
            model_kwargs = {}
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                checkpoint,
                torch_dtype=getattr(torch, self.resolved_dtype),
                **kwargs,
                **model_kwargs,
            )
            .to(self.config.device)
            .eval()
            .requires_grad_(False)
        )
        self.capabilities = Capabilities(
            incremental_text=True, cancel=True, device=str(self.model.device)
        )
        self.runtime_details = {
            "requested_device": self.config.device,
            "device": str(self.model.device),
            "dtype": self.resolved_dtype,
            "attention": self.config.attn_implementation,
        }

    async def stream(self, messages, gen_id, max_tokens):
        def produce(publish, stop):
            import torch
            from transformers import StoppingCriteria, StoppingCriteriaList, TextStreamer

            class Cancel(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return stop.is_set()

            model_type = self.model.config.model_type
            prefilled_reasoning = model_type == "lfm3" and self.config.enable_thinking

            class Streamer(TextStreamer):
                def __init__(self, tokenizer, **kwargs):
                    super().__init__(tokenizer, **kwargs)
                    self.reasoning = prefilled_reasoning
                    self.think_tokens = {}
                    if model_type == "lfm3":
                        for tag, opening in (("<think>", True), ("</think>", False)):
                            ids = tokenizer.encode(tag, add_special_tokens=False)
                            if len(ids) != 1:
                                raise ValueError("LFM3 reasoning-token contract changed")
                            self.think_tokens[ids[0]] = opening

                def put(self, value):
                    if self.skip_prompt and self.next_tokens_are_prompt:
                        return super().put(value)
                    if not self.think_tokens:
                        return super().put(value)
                    for token in value.reshape(-1):
                        token_id = int(token.item())
                        if token_id in self.think_tokens:
                            self.reasoning = self.think_tokens[token_id]
                        elif not self.reasoning:
                            super().put(token.reshape(1))

                def on_finalized_text(self, text, stream_end=False):
                    if text:
                        publish(text)

            max_new = min(max_tokens, self.config.max_new_tokens)
            inputs, report = fit_conversation(
                messages,
                lambda turns: self.tokenizer.apply_chat_template(
                    turns,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=self.config.enable_thinking,
                ),
                lambda inputs: inputs["input_ids"].shape[-1],
                self.config.context,
                max_new,
            )
            publish({"generation_id": gen_id, **report})
            inputs = inputs.to(self.model.device)
            kwargs = dict(
                max_new_tokens=max_new,
                do_sample=self.config.temperature > 0,
                repetition_penalty=self.config.repetition_penalty,
                streamer=Streamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True),
                stopping_criteria=StoppingCriteriaList([Cancel()]),
                pad_token_id=self.tokenizer.eos_token_id,
            )
            if self.config.temperature > 0:
                kwargs["temperature"] = self.config.temperature
            with torch.inference_mode():
                self.model.generate(**inputs, **kwargs)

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
