"""Train only the Stage 2 controller: SFT, window likelihood, GRPO or optional PPO."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--objective", choices=("sft", "sft-wl", "grpo", "ppo"))
    parser.add_argument("--initial", help="Initial checkpoint directory; required after SFT")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from script.policy.trainer import run_training

    settings = yaml.safe_load(args.config.read_text())
    for key in ("objective", "initial", "output"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value)
    print(run_training(settings))
