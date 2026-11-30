"""Prepare Stage 2 data from explicitly sourced traces or synthetic algorithm fixtures."""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from core.policy.masks import ActionContext, head_mask
from core.policy.observations import ObservationSchema
from script.policy.dataset import assign_splits, save_episode, write_manifest
from script.policy.rollout import Scenario, demonstration


def synthetic_dataset(directory, episodes=24, seed=42):
    if episodes < 12:
        raise ValueError("Use at least 12 synthetic episodes for independent groups")
    schema, records = ObservationSchema(), []
    kinds = ("correction", "acknowledgement", "hesitation", "question")
    for index in range(episodes):
        kind = kinds[index % len(kinds)]
        family = ("short", "long", "delayed")[(index // 4) % 3]
        scenario = Scenario(kind, seed + index, family=family)
        for hold in (False, True):
            identity = f"synthetic-{index:04d}-{'hold' if hold else 'rules'}"
            data = demonstration(scenario, hold)
            files = save_episode(directory, identity, schema, data)
            records.append(
                {
                    "episode_id": identity,
                    "conversation_id": f"synthetic-{index}",
                    "speakers": [f"speaker-{family}"],
                    "voices": [],
                    "scenario_family": family,
                    "source": "synthetic_abstract_runtime",
                    "source_kind": "synthetic",
                    "scenario": asdict(scenario),
                    "license": "repository-generated",
                    **files,
                }
            )
    return write_manifest(directory, schema, assign_splits(records, seed), seed)


def export_trace(source, directory):
    trace = Path(source["trace"])
    schema_data = json.loads((trace / "policy-schema.json").read_text())
    schema = ObservationSchema(schema_data["semantic_dim"], schema_data["encoder_revision"])
    if schema_data["hash"] != schema.hash:
        raise ValueError("Trace schema mismatch")
    rows = [json.loads(line) for line in (trace / "policy-records.jsonl").read_text().splitlines()]
    if not rows or any(row["schema_hash"] != schema.hash for row in rows):
        raise ValueError("Trace has no compatible policy ticks")
    targets, valid = [], []
    for row in rows:
        context = ActionContext.from_array(row["context"])
        action, known = [], []
        prefix_known = True
        for head in range(4):
            mask = head_mask(context, tuple(action))
            choice = row["action"][head]
            prefix_known &= bool(mask[choice])
            action.append(choice if prefix_known else 0)
            known.append(bool(prefix_known and row["head_valid"][head]))
        targets.append(action)
        valid.append(known)
    data = {
        key: np.asarray([row[key] for row in rows], dtype=dtype)
        for key, dtype in (
            ("x", np.float32),
            ("present", np.bool_),
            ("context", np.bool_),
            ("observed_ns", np.int64),
            ("available_ns", np.int64),
            ("capture_sample", np.int64),
        )
    }
    data.update(
        target=np.asarray(targets, np.int64),
        head_valid=np.asarray(valid, np.bool_),
        schema_hash=np.asarray(schema.hash),
        events=source.get("events", []),
        path=source.get("path", "observed"),
    )
    if data["path"] == "hold":
        for event in data["events"]:
            if event.get("objective") and any(
                row["action"][0] != 0 for row in rows[event["start_tick"] : event["end_tick"]]
            ):
                raise ValueError("WL hold window contains executed floor interventions")
    if source.get("source_kind") == "human":
        raise ValueError("Use dual-channel preprocessing for human recordings, not runtime labels")
    files = save_episode(directory, source["episode_id"], schema, data)
    return schema, {k: v for k, v in source.items() if k not in {"trace", "events"}} | files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=int, metavar="EPISODES")
    parser.add_argument(
        "--sources", type=Path, help="Local source manifest; requires identities/license"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--runtime-config", action="append", help="Real ASR profile for human sources"
    )
    args = parser.parse_args()
    if args.synthetic:
        if args.sources:
            parser.error("Choose synthetic or source traces")
        manifest = synthetic_dataset(args.output, args.synthetic, args.seed)
    elif args.sources:
        records, schema = [], None
        for source in json.loads(args.sources.read_text()):
            if source.get("source_kind") == "human":
                from core.config import load_config
                from script.policy.preprocess import collect_dialogue

                if not args.runtime_config:
                    parser.error("Human sources require --runtime-config with real ASR")
                current, record = asyncio.run(
                    collect_dialogue(source, load_config(args.runtime_config), args.output)
                )
            else:
                current, record = export_trace(source, args.output)
            if schema and current.hash != schema.hash:
                raise ValueError("Cannot mix incompatible feature schemas")
            schema = current
            records.append(record)
        manifest = write_manifest(args.output, schema, assign_splits(records, args.seed), args.seed)
    else:
        parser.error("Supply --synthetic or --sources")
    print(manifest)


if __name__ == "__main__":
    main()
