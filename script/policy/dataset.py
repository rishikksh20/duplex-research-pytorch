"""Validated contiguous episodes, group splits and recurrent batch collation."""

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from core.policy.actions import VOCABULARY
from core.policy.masks import CONTEXT_NAMES, ActionContext, action_masks
from core.policy.observations import ObservationSchema
from core.utils.assets import sha256
from core.utils.model_cache import atomic_json

FORMAT = "duplex-policy-dataset-v2"


def split_hash(records):
    keys = ("episode_id", "split", "conversation_id", "speakers", "scenario_family", "voices")
    description = [{key: row.get(key) for key in keys} for row in records]
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def check_splits(records):
    seen, ids = {}, set()
    for row in records:
        if row["episode_id"] in ids:
            raise ValueError("Duplicate episode ID")
        ids.add(row["episode_id"])
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("Unknown dataset split")
        if not row.get("license") or not row.get("source") or not row.get("speakers"):
            raise ValueError("Episode requires source, license and explicit speaker identities")
        source = "".join(c for c in row["source"].lower() if c.isalnum())
        if "fullduplexbench" in source and row["split"] != "test":
            raise ValueError("Full-Duplex-Bench is evaluation-only")
        groups = [("conversation", row["conversation_id"])]
        groups += [("speaker", value) for value in row["speakers"]]
        groups += [("voice", value) for value in row.get("voices", [])]
        if row.get("scenario_family"):
            groups.append(("family", row["scenario_family"]))
        for key in groups:
            if key in seen and seen[key] != row["split"]:
                raise ValueError(f"Dataset split leakage: {key}")
            seen[key] = row["split"]


def assign_splits(records, seed=42):
    """Union connected conversations/speakers/families/voices before splitting."""
    parent = list(range(len(records)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, row in enumerate(records):
        keys = [("conversation", row["conversation_id"])]
        keys += [("speaker", value) for value in row["speakers"]]
        keys += [("voice", value) for value in row.get("voices", [])]
        if row.get("scenario_family"):
            keys.append(("family", row["scenario_family"]))
        for key in keys:
            if key in owners:
                parent[root(i)] = root(owners[key])
            owners[key] = i
    groups = {}
    for i in range(len(records)):
        groups.setdefault(root(i), []).append(i)
    if len(groups) < 3:
        raise ValueError("Need at least three independent groups for train/validation/test")
    ordered = sorted(
        groups.values(),
        key=lambda indices: hashlib.sha256(
            f"{seed}:".encode()
            + json.dumps(sorted(records[i]["episode_id"] for i in indices)).encode()
        ).hexdigest(),
    )
    validation, test = max(1, round(len(ordered) * 0.15)), max(1, round(len(ordered) * 0.15))
    for position, indices in enumerate(ordered):
        split = (
            "validation"
            if position < validation
            else "test"
            if position < validation + test
            else "train"
        )
        for i in indices:
            records[i]["split"] = split
    check_splits(records)
    return records


def write_manifest(directory, schema, records, seed=42):
    check_splits(records)
    path = Path(directory) / "manifest.json"
    atomic_json(
        path,
        {
            "format": FORMAT,
            "schema": schema.describe(),
            "schema_hash": schema.hash,
            "split_hash": split_hash(records),
            "seed": seed,
            "episodes": records,
        },
    )
    return path


def validate_episode(data, schema, path="observed"):
    x, present, target, valid = (data[k] for k in ("x", "present", "target", "head_valid"))
    length, width = x.shape
    if present.dtype != np.bool_ or valid.dtype != np.bool_ or target.dtype.kind not in "iu":
        raise ValueError("Invalid observation/label mask dtypes")
    if data["context"].dtype != np.bool_:
        raise ValueError("Action contexts must be Boolean")
    if (target < -1).any():
        raise ValueError("Unknown labels must be -1")
    if not 0 < length <= 50000 or width != len(schema.names):
        raise ValueError("Invalid episode dimensions")
    if (
        present.shape != x.shape
        or data["available_ns"].shape != x.shape
        or target.shape != (length, 4)
        or valid.shape != target.shape
        or data["context"].shape != (length, len(CONTEXT_NAMES))
    ):
        raise ValueError("Episode array shape mismatch")
    if not np.isfinite(x).all() or np.any(x[~present] != 0):
        raise ValueError("Missing/nonfinite observations must use neutral fill")
    times = data["observed_ns"]
    if times.shape != (length,) or np.any(np.diff(times) <= 0):
        raise ValueError("Episode observations must be strictly ordered")
    samples = data["capture_sample"]
    if samples.shape != (length,) or (samples < 0).any() or (np.diff(samples) < 0).any():
        raise ValueError("Capture indices must be monotonic")
    if np.any(data["available_ns"][present] > np.broadcast_to(times[:, None], x.shape)[present]):
        raise ValueError("Future observation leakage")
    if str(data["schema_hash"]) != schema.hash:
        raise ValueError("Episode schema hash mismatch")
    conditioning = np.where(target >= 0, target, 0)
    legal = [np.empty((length, len(v)), np.bool_) for v in VOCABULARY]
    for tick, (row, action) in enumerate(zip(data["context"], conditioning, strict=True)):
        masks = action_masks(ActionContext.from_array(row), action)
        for head, mask in enumerate(masks):
            legal[head][tick] = mask
            if valid[tick, head] and (target[tick, head] < 0 or not mask[action[head]]):
                raise ValueError("Labelled action is not legal")
    if np.any(valid & (target < 0)):
        raise ValueError("Unknown labels cannot be valid")
    for event in data.get("events", []):
        start, end = event["start_tick"], event["end_tick"]
        if not 0 <= start < end <= length or not 0 < event.get("confidence", 1) <= 1:
            raise ValueError("Invalid event window")
        if not event.get("provenance"):
            raise ValueError("Event windows require annotation provenance")
        if event.get("objective"):
            if event["objective"] not in {"yield", "stop"}:
                raise ValueError("Unknown event objective")
            if path != "hold":
                raise ValueError("Window likelihood requires an explicitly reconstructed hold path")
            if (
                data["context"][start:end, CONTEXT_NAMES.index("paused")].any()
                or not data["context"][start:end, CONTEXT_NAMES.index("playing")].all()
            ):
                raise ValueError("Likelihood windows must stay on the still-speaking path")
            indices = (2,) if event["objective"] == "yield" else (1, 2)
            if event.get("want_event") and not legal[0][start:end, indices].any():
                raise ValueError("Desired event is illegal throughout its window")
    return legal


def save_episode(directory, episode_id, schema, data):
    if not episode_id or Path(episode_id).name != episode_id or episode_id in {".", ".."}:
        raise ValueError("Episode ID must be a filename, not a path")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    events = data.get("events", [])
    validate_episode(data, schema, data.get("path", "observed"))
    feature = directory / f"{episode_id}.npz"
    event_file = directory / f"{episode_id}.events.json"
    np.savez_compressed(feature, **{k: v for k, v in data.items() if isinstance(v, np.ndarray)})
    atomic_json(event_file, events)
    return {
        "feature_file": feature.name,
        "feature_sha256": sha256(feature),
        "events_file": event_file.name,
        "events_sha256": sha256(event_file),
        "path": data.get("path", "observed"),
    }


class PolicyDataset:
    def __init__(self, manifest, split, window=None, burn_in=0):
        if (window is not None and window <= 0) or burn_in < 0:
            raise ValueError("Window must be positive and burn-in nonnegative")
        self.path = Path(manifest)
        self.manifest = json.loads(self.path.read_text())
        if self.manifest["format"] != FORMAT:
            raise ValueError("Unsupported policy dataset format")
        raw = self.manifest["schema"]
        self.schema = ObservationSchema(raw["semantic_dim"], raw["encoder_revision"])
        if raw != self.schema.describe() or self.manifest["schema_hash"] != self.schema.hash:
            raise ValueError("Dataset schema mismatch")
        check_splits(self.manifest["episodes"])
        if split_hash(self.manifest["episodes"]) != self.manifest["split_hash"]:
            raise ValueError("Dataset split hash mismatch")
        self.records = [r for r in self.manifest["episodes"] if r["split"] == split]
        self.cache = OrderedDict()
        self.index = []
        for i in range(len(self.records)):
            length = len(self._read(i)["x"])
            for start in range(0, length, window or length):
                self.index.append(
                    (i, max(0, start - burn_in), start, min(length, start + (window or length)))
                )

    def _read(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        record = self.records[index]
        feature, events = (self.path.parent / record[k] for k in ("feature_file", "events_file"))
        if sha256(feature) != record["feature_sha256"] or sha256(events) != record["events_sha256"]:
            raise ValueError("Policy data checksum mismatch")
        with np.load(feature, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        data["events"] = json.loads(events.read_text())
        data["legal"] = validate_episode(data, self.schema, record["path"])
        self.cache[index] = data
        if len(self.cache) > 2:
            self.cache.popitem(last=False)
        return data

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        episode, begin, start, end = self.index[index]
        full = self._read(episode)
        result = {
            key: full[key][begin:end].copy()
            for key in (
                "x",
                "present",
                "target",
                "head_valid",
                "context",
                "observed_ns",
                "available_ns",
                "capture_sample",
            )
        }
        result["legal"] = [mask[begin:end].copy() for mask in full["legal"]]
        result["burn_in"] = start - begin
        result["events"] = [
            {**e, "start_tick": e["start_tick"] - begin, "end_tick": e["end_tick"] - begin}
            for e in full["events"]
            if start <= e["start_tick"] < e["end_tick"] <= end
        ]
        result["episode_id"] = self.records[episode]["episode_id"]
        return result


def collate(episodes):
    import torch

    length, width = max(len(e["x"]) for e in episodes), episodes[0]["x"].shape[-1]
    batch = len(episodes)
    result = {
        "x": torch.zeros(batch, length, width),
        "present": torch.zeros(batch, length, width, dtype=torch.bool),
        "target": torch.zeros(batch, length, 4, dtype=torch.long),
        "head_valid": torch.zeros(batch, length, 4, dtype=torch.bool),
        "valid": torch.zeros(batch, length, dtype=torch.bool),
        "context": np.zeros((batch, length, len(CONTEXT_NAMES)), np.bool_),
        "events": [e["events"] for e in episodes],
        "lengths": torch.tensor([len(e["x"]) for e in episodes]),
        "burn_in": torch.tensor([e["burn_in"] for e in episodes]),
    }
    result["context"][..., 0] = True  # Padding has forced no-ops.
    for i, episode in enumerate(episodes):
        size = len(episode["x"])
        for key in ("x", "present", "head_valid"):
            result[key][i, :size] = torch.as_tensor(episode[key])
        result["target"][i, :size] = torch.as_tensor(np.maximum(episode["target"], 0))
        result["context"][i, :size] = episode["context"]
        result["valid"][i, episode["burn_in"] : size] = True
        result["head_valid"][i] &= result["valid"][i, :, None]
    return result
