"""Optional learned/shadow adapter with the existing deterministic decision facade."""

import asyncio
from collections import OrderedDict
from dataclasses import asdict
from typing import Protocol

from core.policy.actions import Decision
from core.policy.masks import ActionContext, action_masks
from core.policy.observations import ObservationSchema, observe, semantic_texts, text_key
from core.policy.rules import RuleBasedOrchestrator
from core.utils.workers import StreamWorker


class Controller(Protocol):
    def decide(self, state, now_ns) -> Decision: ...


def policy_schema(config):
    p = config.policy
    identity = (
        f"{p.semantic_model_id}@{p.semantic_revision}:mean-prefix-l2-v1"
        if p.semantic_dim
        else "none"
    )
    return ObservationSchema(p.semantic_dim, identity)


def create_policy(config):
    if (
        config.policy.type == "heuristic"
        and not config.policy.record
        and not config.policy.semantic_dim
    ):
        return RuleBasedOrchestrator(config)
    return PolicyController(config)


class PolicyController:
    def __init__(self, config):
        self.config = config
        self.rules = RuleBasedOrchestrator(config)
        self.schema = policy_schema(config)
        self.model = self.normalizer = self.hidden = None
        self.last_record = None
        self.failed = None
        self.encoder = self.tokenizer = None
        self.encoder_worker = StreamWorker(2, config.runtime.cancel_timeout_s)
        self.encoding = set()
        self.cache = OrderedDict()
        self.request_id = 0

    @property
    def learned_control(self):
        return (
            self.model is not None and self.config.policy.mode == "control" and self.failed is None
        )

    async def start(self):
        if self.config.policy.type == "gru":
            from core.policy.checkpoint import load_checkpoint

            self.model, _, self.normalizer, _ = await asyncio.to_thread(
                load_checkpoint,
                self.config.policy.checkpoint,
                self.schema,
                self.config.policy.device,
            )
        if self.schema.semantic_dim:
            await asyncio.to_thread(self._load_encoder)

    def _load_encoder(self):
        from transformers import AutoModel, AutoTokenizer

        checkpoint = self.config.policy.semantic_checkpoint
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.encoder = (
            AutoModel.from_pretrained(checkpoint, local_files_only=True)
            .eval()
            .requires_grad_(False)
        )

    async def encode(self, channel, text, generation_id):
        self.request_id += 1
        request = self.request_id
        key = text_key(text)

        def produce(publish, stop):
            import torch

            if key in self.cache:
                vector = self.cache[key]
                self.cache.move_to_end(key)
            else:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
                with torch.inference_mode():
                    outputs = self.encoder(**inputs, use_cache=False).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    pooled = (outputs * mask).sum(1) / mask.sum(1).clamp_min(1)
                    if pooled.shape[-1] < self.schema.semantic_dim:
                        raise ValueError("Semantic dimension exceeds encoder hidden size")
                    vector = (
                        torch.nn.functional.normalize(
                            pooled[0, : self.schema.semantic_dim].float(), dim=-1
                        )
                        .cpu()
                        .numpy()
                        .copy()
                    )
                self.cache[key] = vector
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            publish(
                {"channel": channel, "key": key, "vector": vector, "generation_id": generation_id}
            )

        async for result in self.encoder_worker.stream(request, produce):
            return result

    def requests(self, state):
        if not self.schema.semantic_dim:
            return []
        jobs = []
        for channel, text in semantic_texts(state).items():
            item = state.policy_semantics.get(channel)
            if (
                text
                and channel not in self.encoding
                and not (
                    item and item["key"] == text_key(text) and item["generation_id"] == state.gen_id
                )
            ):
                self.encoding.add(channel)
                jobs.append((channel, text, state.gen_id))
        return jobs

    def decide(self, state, now_ns):
        observation = observe(state, now_ns, self.config, self.schema, state.policy_semantics)
        proposed = None
        model_logp = None
        if self.model is not None and self.failed is None:
            import torch

            from core.policy.probability import distribution

            try:
                device = self.config.policy.device
                x = self.normalizer.apply(observation["x"], observation["present"])
                with torch.inference_mode():
                    logits, _, self.hidden = self.model(
                        torch.as_tensor(x, device=device)[None, None],
                        torch.as_tensor(observation["present"], device=device)[None, None],
                        self.hidden,
                    )
                    result = distribution(logits, observation["context"][None, None], greedy=True)
                proposed = Decision.from_indices(result["actions"][0, 0].tolist())
                model_logp = float(result["logp"].item())
            except (ValueError, RuntimeError) as error:
                self.failed = str(error)
                self.hidden = None
        decision = (
            proposed if self.learned_control and proposed else self.rules.decide(state, now_ns)
        )
        action = decision.indices()
        context = ActionContext.from_array(observation["context"])
        masks = action_masks(context, action)
        prefix_valid = True
        head_valid = []
        for mask, selected in zip(masks, action, strict=False):
            prefix_valid &= mask[selected]
            head_valid.append(bool(prefix_valid and sum(mask) > 1))
        self.last_record = {
            **observation,
            "action": action,
            "head_valid": head_valid,
            "legal": masks,
            "behavior": "greedy_gru" if self.learned_control else "heuristic",
            "proposal": asdict(proposed) if proposed else None,
            "model_logp": model_logp,
            "override": self.failed,
            "schema_hash": self.schema.hash,
        }
        return decision

    async def close(self):
        await self.encoder_worker.close()
        self.encoder = self.tokenizer = self.model = self.hidden = None
        self.cache.clear()
