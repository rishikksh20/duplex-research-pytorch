"""Reproducible small-controller learning; no specialist training or live RL."""

import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.policy.checkpoint import Normalizer, load_checkpoint, save_checkpoint
from core.policy.model import DuplexPolicy
from core.policy.probability import categorical_kl, distribution
from core.utils.assets import sha256
from core.utils.model_cache import atomic_json
from script.policy.dataset import PolicyDataset, collate
from script.policy.losses import (
    clipped_actor_loss,
    generalized_advantages,
    group_advantages,
    ppo_loss,
    sft_loss,
    window_likelihood,
)
from script.policy.rollout import Scenario, SyntheticEnvironment
from script.policy.settings import TrainingSettings


def tensors(batch, normalizer, device):
    x = normalizer.apply(batch["x"].numpy(), batch["present"].numpy())
    return torch.as_tensor(x, device=device), batch["present"].to(device)


def evaluate(model, dataset, normalizer, device="cpu"):
    confusion = [np.zeros((n, n), np.int64) for n in (4, 3, 2, 2)]
    confidence, correct = [[] for _ in range(4)], [[] for _ in range(4)]
    losses, windows = [], []
    event_confusion = {
        "true_positive": 0,
        "false_positive": 0,
        "true_negative": 0,
        "false_negative": 0,
    }
    model.eval()
    with torch.inference_mode():
        for episode in dataset:
            batch = collate([episode])
            logits, _, _ = model(*tensors(batch, normalizer, device))
            result = distribution(logits, batch["context"], batch["target"].to(device))
            losses.append(
                float(
                    sft_loss(
                        result,
                        batch["target"].to(device),
                        batch["head_valid"].to(device),
                        batch["valid"].to(device),
                    )
                )
            )
            windows.append(
                float(
                    window_likelihood(
                        logits[0], result["masks"][0], batch["events"], batch["valid"].to(device)
                    )
                )
            )
            floor_lp = (
                logits[0].double().masked_fill(~result["masks"][0], -torch.inf).log_softmax(-1)
            )
            for event in episode["events"]:
                if not event.get("objective"):
                    continue
                indices = (2,) if event["objective"] == "yield" else (1, 2)
                others = [i for i in range(4) if i not in indices]
                survival = torch.logsumexp(
                    floor_lp[0, event["start_tick"] : event["end_tick"]][:, others], -1
                ).sum()
                hit = float(-torch.expm1(survival)) >= 0.5
                key = (
                    ("true_positive" if event["want_event"] else "false_positive")
                    if hit
                    else ("false_negative" if event["want_event"] else "true_negative")
                )
                event_confusion[key] += 1
            for head, lp in enumerate(result["full_logps"]):
                mask = batch["head_valid"][..., head] & result["active"][..., head].cpu()
                truth = batch["target"][..., head][mask].numpy()
                prediction = lp.argmax(-1).cpu()[mask].numpy()
                for t, p in zip(truth, prediction, strict=True):
                    confusion[head][t, p] += 1
                confidence[head].extend(lp.exp().max(-1).values.cpu()[mask].tolist())
                correct[head].extend((truth == prediction).tolist())
    heads = []
    for matrix, probs, hits in zip(confusion, confidence, correct, strict=True):
        true_positive = matrix.diagonal()
        denominator = matrix.sum(0) + matrix.sum(1)
        f1 = np.divide(
            2 * true_positive, denominator, out=np.zeros(len(matrix)), where=denominator > 0
        )
        ece = 0.0
        for lower in np.arange(0, 1, 0.1):
            selection = np.minimum((np.asarray(probs) * 10).astype(int), 9) == round(lower * 10)
            if selection.any():
                ece += selection.mean() * abs(
                    np.asarray(probs)[selection].mean() - np.asarray(hits)[selection].mean()
                )
        heads.append(
            {
                "confusion": matrix.tolist(),
                "macro_f1": float(f1.mean()),
                "calibration_ece": float(ece),
                "labelled_decisions": int(matrix.sum()),
            }
        )
    return {
        "heads": heads,
        "sft_loss": float(np.mean(losses)) if losses else None,
        "window_loss": float(np.mean(windows)) if windows else None,
        "episodes": len(dataset),
        "event_confusion_at_probability_0_5": event_confusion,
        "conditioning": "recorded_head_prefixes",
        "note": "Offline event labels; no real-user gain claim.",
    }


def collect_trajectory(model, normalizer, scenario, device):
    env, hidden, rows, actions, logps, values = SyntheticEnvironment(scenario), None, [], [], [], []
    model.eval()
    with torch.inference_mode():
        for _ in range(scenario.duration):
            observation = env.observation()
            normalized = normalizer.apply(observation["x"], observation["present"])
            logits, value, hidden = model(
                torch.as_tensor(normalized, device=device)[None, None],
                torch.as_tensor(observation["present"], device=device)[None, None],
                hidden,
            )
            result = distribution(logits, observation["context"][None, None])
            action = result["actions"][0, 0].cpu().numpy()
            rows.append(observation)
            actions.append(action)
            logps.append(float(result["logp"].item()))
            values.append(float(value.item()) if value is not None else 0)
            env.step(action)
    score, components = env.rewards()
    return {
        "x": np.stack([r["x"] for r in rows]),
        "present": np.stack([r["present"] for r in rows]),
        "context": np.stack([r["context"] for r in rows]),
        "target": np.asarray(actions),
        "head_valid": np.ones((len(rows), 4), np.bool_),
        "burn_in": 0,
        "events": [],
        "reward": score,
        "components": components,
        "old_logp": logps,
        "old_values": values,
    }


def run_training(settings):
    settings = TrainingSettings.model_validate(settings).model_dump(mode="json")
    seed, device = settings.get("seed", 42), settings.get("device", "cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(settings.get("cpu_threads", 2))
    train = PolicyDataset(settings["manifest"], "train")
    validation = PolicyDataset(settings["manifest"], "validation")
    if not len(train) or not len(validation):
        raise ValueError("Training and validation episodes are required")
    objective = settings.get("objective", "sft")
    if objective not in {"sft", "sft-wl", "grpo", "ppo"}:
        raise ValueError("Unknown Stage 2 training objective")
    anchors = [e for e in train if any(event.get("objective") for event in e["events"])]
    if objective != "sft" and not anchors:
        raise ValueError("Post-SFT learning requires valid hold-path likelihood windows")
    output = Path(settings["output"])
    initial = settings.get("initial")
    if initial and output.resolve() == Path(initial).resolve():
        raise ValueError("Output must not overwrite the initial/reference checkpoint")
    if initial:
        model, _, normalizer, initial_metadata = load_checkpoint(initial, train.schema, device)
        if initial_metadata["training"].get("split_hash") != train.manifest["split_hash"]:
            raise ValueError("Continuation requires the original dataset split hash")
        if (
            objective in {"grpo", "ppo"}
            and initial_metadata["training"].get("objective") != "sft-wl"
        ):
            raise ValueError("RL reference must be the immutable SFT+WL checkpoint")
        model.requires_grad_(True)
    else:
        if objective != "sft":
            raise ValueError("SFT+WL/RL requires an explicit initial checkpoint")
        normalizer = Normalizer.fit(iter(train))
        model = DuplexPolicy(
            len(train.schema.names), settings.get("hidden_size", 256), settings.get("layers", 2)
        ).to(device)
    if objective == "ppo" and model.value is None:
        architecture = model.architecture | {"value_head": True}
        with_value = DuplexPolicy(**architecture).to(device)
        with_value.load_state_dict(model.state_dict(), strict=False)
        model = with_value
    reference = (
        copy.deepcopy(model).eval().requires_grad_(False) if objective in {"grpo", "ppo"} else None
    )
    if reference and train.schema.semantic_dim:
        raise ValueError("Synthetic RL supports the explicit telemetry-only schema")
    scenarios = {
        row["conversation_id"]: row["scenario"] for row in train.records if "scenario" in row
    }
    if reference and not scenarios:
        raise ValueError(
            "Stage 2 RL requires explicit synthetic training scenarios; live RL is Stage 3"
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.get("learning_rate", 3e-4))
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "training-config.json", settings)
    reports, best, stale = [], float("inf"), 0
    class_weights = []
    for head, size in enumerate((4, 3, 2, 2)):
        counts = np.zeros(size, np.float64)
        for episode in train:
            take = episode["head_valid"][:, head] & (episode["legal"][head].sum(-1) > 1)
            counts += np.bincount(episode["target"][take, head], minlength=size)
        class_weights.append(
            torch.tensor(
                np.clip(counts.sum() / np.maximum(counts * size, 1), 0.5, 5), dtype=torch.float32
            )
        )
    loader = DataLoader(
        train,
        batch_size=settings.get("batch_size", 16),
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    epochs = settings.get("epochs", 5)
    for epoch in range(epochs):
        model.train()
        losses = []
        extra = {}
        if reference is None:
            for batch in loader:
                logits, _, _ = model(*tensors(batch, normalizer, device))
                result = distribution(logits, batch["context"], batch["target"].to(device))
                loss = sft_loss(
                    result,
                    batch["target"].to(device),
                    batch["head_valid"].to(device),
                    batch["valid"].to(device),
                    class_weights,
                )
                if objective == "sft-wl":
                    loss = loss + settings.get("window_weight", 0.5) * window_likelihood(
                        logits[0],
                        result["masks"][0],
                        batch["events"],
                        batch["valid"].to(device),
                        settings.get("latency_weight", 0),
                    )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                losses.append(float(loss.detach()))
        else:
            group = settings.get("group_size", 8)
            if group < 2:
                raise ValueError("Trajectory groups require at least two rollouts")
            # One behavior policy is fixed until the complete group has been sampled.
            source_id = sorted(scenarios)[epoch % len(scenarios)]
            scenario = Scenario(**scenarios[source_id])
            trajectories = [
                collect_trajectory(model, normalizer, scenario, device) for _ in range(group)
            ]
            rewards = torch.tensor([[t["reward"] for t in trajectories]], device=device)
            advantages = group_advantages(rewards).flatten().detach()
            batch = collate(trajectories)
            anchor_batch = collate(anchors[: settings["batch_size"]])
            old = torch.tensor([t["old_logp"] for t in trajectories], device=device)
            old_values = torch.tensor([t["old_values"] for t in trajectories], device=device)
            for _ in range(settings.get("update_epochs", 2)):
                logits, values, _ = model(*tensors(batch, normalizer, device))
                current = distribution(logits, batch["context"], batch["target"].to(device))
                with torch.no_grad():
                    ref_logits, _, _ = reference(*tensors(batch, normalizer, device))
                    ref = distribution(ref_logits, batch["context"], batch["target"].to(device))
                valid = batch["valid"].to(device) & current["active"].any(-1)
                kl = categorical_kl(current, ref)
                if objective == "grpo":
                    loss = clipped_actor_loss(current["logp"], old, advantages, valid)
                else:
                    reward_steps = torch.zeros_like(old_values)
                    reward_steps[:, -1] = rewards.flatten()
                    terminated = torch.zeros_like(valid)
                    terminated[:, -1] = True  # Scenario end is a true terminal, not a time limit.
                    next_values = torch.cat(
                        (old_values[:, 1:], torch.zeros_like(old_values[:, :1])), -1
                    )
                    adv, returns = generalized_advantages(
                        reward_steps,
                        old_values,
                        next_values,
                        terminated,
                        torch.zeros_like(valid),
                        batch["valid"].to(device),
                    )
                    loss = ppo_loss(current["logp"], old, values, old_values, adv, returns, valid)
                loss = loss + settings.get("kl_weight", 0.02) * (
                    kl * valid
                ).sum() / valid.sum().clamp_min(1)
                anchor_logits, _, _ = model(*tensors(anchor_batch, normalizer, device))
                anchor_result = distribution(
                    anchor_logits, anchor_batch["context"], anchor_batch["target"].to(device)
                )
                auxiliary = window_likelihood(
                    anchor_logits[0],
                    anchor_result["masks"][0],
                    anchor_batch["events"],
                    anchor_batch["valid"].to(device),
                )
                loss = loss + settings["window_weight"] * auxiliary
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                losses.append(float(loss.detach()))
            extra = {
                "reward_mean": float(rewards.mean()),
                "zero_variance_group": bool(rewards.std(unbiased=False) == 0),
                "reference_kl": float(kl.detach().mean()),
                "reward_components": [t["components"] for t in trajectories],
                "environment": "synthetic_abstract_runtime",
                "source_conversation": source_id,
                "scenario": asdict(scenario),
                "environment_steps": group * scenario.duration,
                "clip_fraction": float(
                    (((current["logp"] - old).detach().exp() - 1).abs()[valid] > 0.2).float().mean()
                )
                if valid.any()
                else 0,
            }
        metrics = evaluate(model, validation, normalizer, device)
        report = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "validation": metrics,
            **extra,
        }
        reports.append(report)
        supported = [h["macro_f1"] for h in metrics["heads"] if h["labelled_decisions"]]
        score = 1 - float(np.mean(supported)) + 1e-3 * (metrics["sft_loss"] or 0)
        if objective != "sft":
            score += settings["window_weight"] * (metrics["window_loss"] or 0)
        improved = score < best
        if improved:
            best, stale = score, 0
        else:
            stale += 1
        metadata = {
            "objective": objective,
            "seed": seed,
            "epoch": epoch + 1,
            "split_hash": train.manifest["split_hash"],
            "settings": settings,
            "reference_sha256": sha256(Path(initial) / "policy.pt") if initial else None,
            "class_weights": [weights.tolist() for weights in class_weights],
        }
        save_checkpoint(output / "latest", model, train.schema, normalizer, **metadata)
        if improved:
            save_checkpoint(output / "best", model, train.schema, normalizer, **metadata)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "epoch": epoch + 1,
            },
            output / "optimizer.pt",
        )
        atomic_json(output / "metrics.json", reports)
        print(
            json.dumps(
                {"epoch": epoch + 1, "train_loss": report["train_loss"], "validation_score": score}
            ),
            flush=True,
        )
        if stale >= settings.get("patience", 5):
            break
    return output / "best"
