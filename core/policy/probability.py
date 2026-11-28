"""One conditional categorical implementation for collection and optimization."""

import numpy as np
import torch

from core.policy.masks import ActionContext, head_mask


def distribution(logits, contexts, actions=None, *, greedy=False, generator=None):
    """Leading dimensions are batch/time; downstream masks use actual chosen heads."""
    shape = logits[0].shape[:-1]
    rows = np.asarray(contexts, dtype=np.bool_).reshape(-1, len(ActionContext.__dataclass_fields__))
    if len(rows) != logits[0].numel() // 4:
        raise ValueError("Context/logit shape mismatch")
    supplied = actions is not None
    selected = []
    masks, logps, entropies, active, full_logps = [], [], [], [], []
    if supplied:
        actions = torch.as_tensor(actions, device=logits[0].device, dtype=torch.long).reshape(-1, 4)
    for head, z in enumerate(logits):
        z = z.reshape(-1, z.shape[-1])
        prefix = torch.stack(selected, -1).detach().cpu().tolist() if selected else [[]] * len(rows)
        mask = torch.tensor(
            [
                head_mask(ActionContext.from_array(row), tuple(p))
                for row, p in zip(rows, prefix, strict=False)
            ],
            device=z.device,
            dtype=torch.bool,
        )
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite policy logits")
        lp = z.masked_fill(~mask, -torch.inf).log_softmax(-1)
        if supplied:
            choice = actions[:, head]
        elif greedy:
            choice = lp.argmax(-1)
        else:
            choice = torch.multinomial(lp.exp(), 1, generator=generator).squeeze(-1)
        if ((choice < 0) | (choice >= z.shape[-1])).any():
            raise ValueError("Action outside vocabulary")
        if not mask.gather(-1, choice[:, None]).all():
            raise ValueError("Illegal conditional policy action")
        free = mask.sum(-1) > 1
        logps.append(torch.where(free, lp.gather(-1, choice[:, None]).squeeze(-1), 0))
        entropies.append(-(lp.exp() * lp.masked_fill(~mask, 0)).sum(-1))
        selected.append(choice)
        masks.append(mask.reshape(*shape, -1))
        active.append(free)
        full_logps.append(lp.reshape(*shape, -1))
    return {
        "actions": torch.stack(selected, -1).reshape(*shape, 4),
        "logp": torch.stack(logps, -1).sum(-1).reshape(shape),
        "head_logp": torch.stack(logps, -1).reshape(*shape, 4),
        "entropy": torch.stack(entropies, -1).sum(-1).reshape(shape),
        "active": torch.stack(active, -1).reshape(*shape, 4),
        "masks": masks,
        "full_logps": full_logps,
    }


def categorical_kl(current, reference):
    parts = []
    for lp, ref, mask in zip(
        current["full_logps"], reference["full_logps"], current["masks"], strict=False
    ):
        if not torch.equal(mask, reference["masks"][len(parts)]):
            raise ValueError("KL requires the same conditional action context")
        delta = lp.masked_fill(~mask, 0) - ref.masked_fill(~mask, 0)
        parts.append((lp.exp() * delta).sum(-1))
    return torch.stack(parts, -1).sum(-1)
