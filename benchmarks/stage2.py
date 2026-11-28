"""Held-out policy labels and matched synthetic controller evaluation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from core.policy.checkpoint import load_checkpoint
from core.policy.masks import ActionContext, legal_action
from core.policy.probability import distribution
from core.policy.rules import RuleBasedOrchestrator
from core.utils.model_cache import atomic_json
from script.policy.dataset import PolicyDataset
from script.policy.rollout import Scenario, SyntheticEnvironment
from script.policy.trainer import evaluate


def simulated_comparison(model, normalizer, scenarios):
    rows, elapsed = [], []
    for raw in scenarios:
        for mode in ("masked_heuristic", "gru"):
            env, hidden, conflicts = SyntheticEnvironment(Scenario(**raw)), None, 0
            rules = RuleBasedOrchestrator(env.config)
            for _ in range(env.scenario.duration):
                observation = env.observation()
                start = time.perf_counter()
                if mode == "gru":
                    with torch.inference_mode():
                        logits, _, hidden = model(
                            torch.as_tensor(
                                normalizer.apply(observation["x"], observation["present"])
                            )[None, None],
                            torch.as_tensor(observation["present"])[None, None],
                            hidden,
                        )
                        action = distribution(
                            logits, observation["context"][None, None], greedy=True
                        )["actions"][0, 0].tolist()
                    elapsed.append((time.perf_counter() - start) * 1000)
                else:
                    action = rules.decide(env.state, env.now).indices()
                    if not legal_action(ActionContext.from_array(observation["context"]), action):
                        conflicts += 1
                        action = (0, 0, 0, 0)
                env.step(action)
            reward, components = env.rewards()
            rows.append(
                {
                    "controller": mode,
                    "scenario": raw,
                    "reward": reward,
                    "components": components,
                    "mask_conflicts": conflicts,
                }
            )
    return {
        "scenarios": rows,
        "cpu_policy_compute_ms": {
            "p50": float(np.percentile(elapsed, 50)) if elapsed else None,
            "p95": float(np.percentile(elapsed, 95)) if elapsed else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", type=Path, default=Path("runs/stage2/benchmark.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    dataset = PolicyDataset(args.manifest, args.split)
    model, schema, normalizer, metadata = load_checkpoint(args.checkpoint, dataset.schema)
    if metadata["training"].get("split_hash") != dataset.manifest["split_hash"]:
        raise ValueError("Benchmark requires the checkpoint's reproducible split manifest")
    scenarios = {
        row["conversation_id"]: row["scenario"] for row in dataset.records if "scenario" in row
    }
    report = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "schema_hash": schema.hash,
        "split_hash": dataset.manifest["split_hash"],
        "offline": evaluate(model, dataset, normalizer),
        "simulation": simulated_comparison(model, normalizer, list(scenarios.values()))
        if not schema.semantic_dim
        else None,
        "limitations": (
            "Synthetic queue/context model; no speech quality, human reactions or real-user gain."
        ),
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
