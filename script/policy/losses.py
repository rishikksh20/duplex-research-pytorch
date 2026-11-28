"""Masked SFT, causal event windows, trajectory GRPO and optional PPO/GAE."""

import torch


def sft_loss(result, targets, head_valid, step_valid, class_weights=None):
    valid = head_valid & step_valid[..., None] & result["active"]
    weights = torch.ones_like(result["head_logp"])
    if class_weights is not None:
        for head, values in enumerate(class_weights):
            take = valid[..., head]
            weights[..., head][take] = values.to(targets.device)[targets[..., head][take]]
    parts = []
    for head in range(4):
        take = valid[..., head]
        if take.any():
            parts.append(
                -(result["head_logp"][..., head][take] * weights[..., head][take]).sum()
                / weights[..., head][take].sum().clamp_min(1e-8)
            )
    return sum(parts) if parts else result["head_logp"].sum() * 0


def window_likelihood(floor_logits, floor_masks, events, step_valid, latency_weight=0):
    lp = floor_logits.double().masked_fill(~floor_masks, -torch.inf).log_softmax(-1)
    losses, confidence = [], []
    for batch, windows in enumerate(events):
        for event in windows:
            if not event.get("objective"):
                continue
            start, end = event["start_tick"], event["end_tick"]
            if not 0 <= start < end <= lp.shape[1] or not step_valid[batch, start:end].all():
                raise ValueError("Invalid/padded likelihood window")
            indices = (2,) if event["objective"] == "yield" else (1, 2)
            other = [i for i in range(4) if i not in indices]
            if event["want_event"] and not floor_masks[batch, start:end][:, indices].any():
                raise ValueError("Positive event has no legal hazard")
            survive = torch.logsumexp(lp[batch, start:end][:, other], -1)
            log_survive = survive.sum()
            before = torch.cat((survive.new_zeros(1), survive.cumsum(0)[:-1]))
            enabled = floor_masks[batch, start:end][:, indices].any(-1)
            event_lp = torch.logsumexp(lp[batch, start:end][enabled][:, indices], -1)
            first_hit_lp = before[enabled] + event_lp
            # Log-sum first-hit paths stays differentiable even when 1-survival
            # rounds to zero for an extremely unlikely positive event.
            loss = -torch.logsumexp(first_hit_lp, 0) if event["want_event"] else -log_survive
            if event["want_event"] and latency_weight:
                first_hit = first_hit_lp.softmax(0)
                position = torch.linspace(0, 1, end - start, device=lp.device, dtype=lp.dtype)
                loss = loss + latency_weight * (position[enabled] * first_hit).sum()
            losses.append(loss)
            confidence.append(float(event.get("confidence", 1)))
    if not losses:
        return floor_logits.sum() * 0
    weights = lp.new_tensor(confidence)
    return (torch.stack(losses) * weights).sum() / weights.sum()


def group_advantages(rewards, leave_one_out=False):
    if rewards.ndim != 2 or rewards.shape[-1] < 2 or not torch.isfinite(rewards).all():
        raise ValueError("GRPO needs finite scenario groups of at least two trajectories")
    centered = rewards - rewards.mean(-1, keepdim=True)
    if leave_one_out:
        return centered * rewards.shape[-1] / (rewards.shape[-1] - 1)
    return centered / (rewards.std(-1, unbiased=False, keepdim=True) + 1e-6)


def clipped_actor_loss(new_logp, old_logp, advantages, valid, clip=0.2):
    ratio = (new_logp - old_logp.detach()).clamp(-20, 20).exp()
    if advantages.ndim == 1:
        advantages = advantages[:, None]
    gains = torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    per_episode = (gains * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return -per_episode.mean()


def generalized_advantages(
    rewards, values, next_values, terminated, truncated, valid, gamma=0.99, lam=0.95
):
    """Truncations bootstrap their final state, but never carry into another episode."""
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[:, 0])
    for tick in reversed(range(rewards.shape[1])):
        delta = (
            rewards[:, tick]
            + gamma * next_values[:, tick] * (~terminated[:, tick])
            - values[:, tick]
        )
        carry = delta + gamma * lam * carry * (~terminated[:, tick]) * (~truncated[:, tick])
        carry = torch.where(valid[:, tick], carry, 0)
        advantages[:, tick] = carry
    return advantages, advantages + values


def ppo_loss(new_logp, old_logp, values, old_values, advantages, returns, valid, clip=0.2):
    if not valid.any():
        return new_logp.sum() * 0 + values.sum() * 0
    chosen = advantages[valid]
    normalized = (advantages - chosen.mean()) / chosen.std(unbiased=False).clamp_min(1e-6)
    actor = clipped_actor_loss(new_logp, old_logp, normalized, valid, clip)
    clipped_values = old_values + (values - old_values).clamp(-clip, clip)
    error = torch.maximum((values - returns).square(), (clipped_values - returns).square())
    critic = (error * valid).sum() / valid.sum().clamp_min(1)
    return actor + 0.5 * critic
