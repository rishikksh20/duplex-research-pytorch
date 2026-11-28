"""Strict, portable controller artifacts; normalization uses only the training split."""

import json
from pathlib import Path

import numpy as np

from core.policy.actions import ACTION_HASH, VOCABULARY
from core.policy.observations import ObservationSchema
from core.utils.assets import sha256
from core.utils.model_cache import atomic_json


class Normalizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)
        if (
            self.mean.ndim != 1
            or self.std.shape != self.mean.shape
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or (self.std <= 0).any()
        ):
            raise ValueError("Invalid feature normalizer")

    @classmethod
    def fit(cls, episodes):
        count = total = square = None
        for episode in episodes:
            x, present = episode["x"].astype(np.float64), episode["present"]
            if count is None:
                count = np.zeros(x.shape[-1], np.float64)
                total = np.zeros_like(count)
                square = np.zeros_like(count)
            count += present.sum(0)
            total += np.where(present, x, 0).sum(0)
            square += np.where(present, x * x, 0).sum(0)
        if count is None:
            raise ValueError("Cannot fit normalization without training episodes")
        mean = total / np.maximum(count, 1)
        variance = np.maximum(square / np.maximum(count, 1) - mean * mean, 0)
        return cls(mean, np.maximum(np.sqrt(variance), 1e-3))

    def apply(self, x, present):
        return np.where(present, np.clip((x - self.mean) / self.std, -10, 10), 0).astype(np.float32)

    def describe(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "fit_split": "train"}


def save_checkpoint(path, model, schema, normalizer, **training):
    import torch

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "policy.pt")
    atomic_json(
        path / "policy.json",
        {
            "format": "duplex-policy-v2",
            "schema": schema.describe(),
            "schema_hash": schema.hash,
            "action_hash": ACTION_HASH,
            "vocabulary": VOCABULARY,
            "architecture": model.architecture,
            "normalizer": normalizer.describe(),
            "training": training,
            "weights_sha256": sha256(path / "policy.pt"),
        },
    )


def load_checkpoint(path, expected_schema=None, device="cpu"):
    import torch

    from core.policy.model import DuplexPolicy

    path = Path(path)
    metadata = json.loads((path / "policy.json").read_text())
    if (
        metadata.get("format") != "duplex-policy-v2"
        or metadata.get("action_hash") != ACTION_HASH
        or metadata.get("vocabulary") != [list(v) for v in VOCABULARY]
    ):
        raise ValueError("Incompatible policy checkpoint/action vocabulary")
    saved = metadata["schema"]
    schema = ObservationSchema(saved["semantic_dim"], saved["encoder_revision"])
    if (
        saved != schema.describe()
        or metadata.get("schema_hash") != schema.hash
        or (expected_schema and schema.hash != expected_schema.hash)
    ):
        raise ValueError("Incompatible policy feature schema")
    normalizer = Normalizer(metadata["normalizer"]["mean"], metadata["normalizer"]["std"])
    if len(normalizer.mean) != len(schema.names) or metadata["normalizer"]["fit_split"] != "train":
        raise ValueError("Incompatible policy normalization")
    if metadata["architecture"]["input_dim"] != len(schema.names):
        raise ValueError("Policy architecture does not match feature schema")
    if sha256(path / "policy.pt") != metadata["weights_sha256"]:
        raise ValueError("Policy weights checksum mismatch")
    model = DuplexPolicy(**metadata["architecture"])
    model.load_state_dict(torch.load(path / "policy.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval().requires_grad_(False), schema, normalizer, metadata
