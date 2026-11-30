import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from core.policy.masks import ActionContext  # noqa: E402
from core.policy.model import DuplexPolicy  # noqa: E402
from core.policy.probability import categorical_kl, distribution  # noqa: E402
from script.policy.losses import (  # noqa: E402
    clipped_actor_loss,
    generalized_advantages,
    group_advantages,
    ppo_loss,
    sft_loss,
    window_likelihood,
)


def test_sample_and_training_joint_logp_parity_for_conditional_heads():
    contexts = np.stack(
        [ActionContext(response=True, valid_generation=True, phrase=True).array()] * 32
    )
    logits = [torch.randn(32, size, requires_grad=True) for size in (4, 3, 2, 2)]
    sampled = distribution(logits, contexts, generator=torch.Generator().manual_seed(42))
    replayed = distribution(logits, contexts, sampled["actions"])
    torch.testing.assert_close(sampled["logp"], replayed["logp"])
    torch.testing.assert_close(categorical_kl(sampled, replayed), torch.zeros(32))
    assert torch.all(replayed["head_logp"][~replayed["active"]] == 0)
    (-replayed["logp"].mean()).backward()
    for z, mask in zip(logits, sampled["masks"], strict=True):
        assert torch.all(z.grad[~mask] == 0)
    zeros = [torch.zeros(1, size) for size in (4, 3, 2, 2)]
    result = distribution(zeros, contexts[:1], torch.tensor([[0, 0, 1, 0]]))
    assert result["logp"].item() == pytest.approx(math.log(1 / 6))


def test_gru_is_causal_and_streaming_matches_batched():
    torch.manual_seed(1)
    model = DuplexPolicy(5, hidden_size=8, layers=2).eval()
    x, present = torch.randn(2, 8, 5), torch.ones(2, 8, 5, dtype=torch.bool)
    with torch.inference_mode():
        batch, _, _ = model(x, present)
        hidden, pieces = None, []
        for tick in range(8):
            z, _, hidden = model(x[:, tick : tick + 1], present[:, tick : tick + 1], hidden)
            pieces.append(z)
        changed = x.clone()
        changed[:, 4:] += 100
        future, _, _ = model(changed, present)
    for head in range(4):
        torch.testing.assert_close(batch[head], torch.cat([p[head] for p in pieces], dim=1))
        torch.testing.assert_close(batch[head][:, :4], future[head][:, :4])


@pytest.mark.parametrize("want", [True, False])
def test_window_hazards_match_hand_calculation_and_masked_gradients(want):
    logits = torch.tensor([[[math.log(0.75), 0, math.log(0.25), 0]] * 2], requires_grad=True)
    masks = torch.tensor([[[True, False, True, False]] * 2])
    event = {"start_tick": 0, "end_tick": 2, "objective": "yield", "want_event": want}
    loss = window_likelihood(logits, masks, [[event]], torch.ones(1, 2, dtype=torch.bool))
    assert loss.item() == pytest.approx(-math.log(1 - 0.75**2) if want else -math.log(0.75**2))
    loss.backward()
    assert torch.all(logits.grad[~masks] == 0)
    with pytest.raises(ValueError, match="no legal"):
        window_likelihood(
            logits,
            masks & torch.tensor([True, True, False, True]),
            [[event | {"want_event": True}]],
            torch.ones(1, 2, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="window"):
        window_likelihood(logits, masks, [[event]], torch.tensor([[True, False]]))


def test_equal_group_rewards_and_clipped_trajectory_loss_are_stable():
    rewards = torch.tensor([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]])
    advantages = group_advantages(rewards)
    torch.testing.assert_close(advantages[0], torch.zeros(3))
    assert advantages[1].sum().item() == pytest.approx(0)
    new = torch.tensor([[math.log(2), 99.0]], requires_grad=True)
    old = torch.zeros_like(new, requires_grad=True)
    loss = clipped_actor_loss(new, old, torch.tensor([1.0]), torch.tensor([[True, False]]))
    assert loss.item() == pytest.approx(-1.2)
    loss.backward()
    assert old.grad is None and new.grad[0, 1] == 0
    with pytest.raises(ValueError):
        group_advantages(torch.ones(2, 1))


def test_gae_terminal_truncation_and_padding_do_not_mix_episodes():
    rewards = torch.tensor([[1.0, 2.0, 999.0]])
    values = torch.tensor([[2.0, 3.0, 888.0]])
    next_values = torch.tensor([[5.0, 7.0, 777.0]])
    valid = torch.tensor([[True, True, False]])
    terminal = torch.tensor([[True, False, False]])
    truncated = torch.tensor([[False, True, False]])
    adv, _ = generalized_advantages(rewards, values, next_values, terminal, truncated, valid, 1, 1)
    torch.testing.assert_close(adv, torch.tensor([[-1.0, 6.0, 0.0]]))
    truncated[0, 0], terminal[0, 0] = True, False
    adv, _ = generalized_advantages(rewards, values, next_values, terminal, truncated, valid, 1, 1)
    assert adv[0, 0].item() == 4
    assert (
        ppo_loss(values, values, values, values, adv, values, ~torch.ones_like(valid)).item() == 0
    )


def test_sft_does_not_read_unknown_or_padded_targets():
    context = np.stack([ActionContext().array()] * 2)[None]
    logits = [torch.randn(1, 2, n, requires_grad=True) for n in (4, 3, 2, 2)]
    result = distribution(logits, context, torch.zeros(1, 2, 4, dtype=torch.long))
    target = torch.full((1, 2, 4), 999)
    loss = sft_loss(
        result,
        target,
        torch.zeros_like(target, dtype=torch.bool),
        torch.zeros(1, 2, dtype=torch.bool),
        [torch.ones(n) for n in (4, 3, 2, 2)],
    )
    assert loss.item() == 0
    loss.backward()


def test_unlikely_positive_window_retains_a_finite_nonzero_gradient():
    logits = torch.tensor([[[0.0, -1000.0, -1000.0, -1000.0]] * 2], requires_grad=True)
    masks = torch.tensor([[[True, False, True, False]] * 2])
    events = [[{"start_tick": 0, "end_tick": 2, "objective": "yield", "want_event": True}]]
    loss = window_likelihood(logits, masks, events, torch.ones(1, 2, dtype=torch.bool))
    assert loss.item() == pytest.approx(1000 - math.log(2))
    loss.backward()
    assert logits.grad[0, 0, 2].item() < -0.4


def test_window_with_a_temporarily_illegal_hazard_has_no_nan_gradient():
    logits = torch.zeros(1, 2, 4, requires_grad=True)
    masks = torch.tensor([[[True, False, False, False], [True, False, True, False]]])
    events = [[{"start_tick": 0, "end_tick": 2, "objective": "yield", "want_event": True}]]
    loss = window_likelihood(logits, masks, events, torch.ones(1, 2, dtype=torch.bool))
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and torch.all(logits.grad[0, 0] == 0)


def test_sft_sums_head_means_without_diluting_sparse_ack_labels():
    logp = torch.tensor([[[-2.0, -3.0, -1.0, -4.0], [-2.0, -3.0, -1.0, -4.0]]], requires_grad=True)
    active = torch.ones_like(logp, dtype=torch.bool)
    valid = torch.tensor([[[True, True, True, True], [True, False, False, False]]])
    loss = sft_loss(
        {"head_logp": logp, "active": active},
        torch.zeros_like(logp, dtype=torch.long),
        valid,
        torch.ones(1, 2, dtype=torch.bool),
    )
    assert loss.item() == pytest.approx(10)
