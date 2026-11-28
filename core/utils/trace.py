"""Versioned JSONL and bounded, named causal feature chunks."""

import json
import platform
import resource
import time
import uuid
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from zoneinfo import ZoneInfo

import numpy as np

from core.config import Config
from core.policy.features import FEATURE_HASH, FEATURE_NAMES


class Trace:
    def __init__(self, config: Config, observer=None):
        self.observer = observer
        stamp = datetime.now(ZoneInfo("Asia/Colombo")).strftime("%Y%m%d-%H%M%S")
        self.path = config.logging.trace_dir / f"{stamp}-{uuid.uuid4().hex[:8]}"
        self.path.mkdir(parents=True)
        self.file = (self.path / "events.jsonl").open("w")
        self.started_ns = time.monotonic_ns()
        self.chunk_size = config.logging.feature_chunk_ticks
        self.features: list = []
        self.feature_times: list = []
        self.chunk_index = 0
        self.closed = False
        self.policy_file = None
        resolved = config.model_dump(mode="json")
        (self.path / "config.json").write_text(json.dumps(resolved, indent=2))
        packages = {}
        for package in ("torch", "transformers", "pocket-tts", "numpy", "websockets"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        (self.path / "environment.json").write_text(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "packages": packages,
                },
                indent=2,
            )
        )
        (self.path / "feature-schema.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "names": FEATURE_NAMES,
                    "hash": FEATURE_HASH,
                    "description": (
                        "Stage 1 telemetry; semantic embedding projections belong to Stage 2"
                    ),
                },
                indent=2,
            )
        )
        if config.assets.manifest:
            (self.path / "asset-manifest.json").write_bytes(config.assets.manifest.read_bytes())

    def write(self, kind: str, **fields):
        if not self.closed:
            event = {
                "schema_version": 2,
                "kind": kind,
                "observed_ns": time.monotonic_ns(),
                **fields,
            }
            self.file.write(json.dumps(event) + "\n")
            self.file.flush()
            if self.observer:
                self.observer(event)

    def feature(self, vector, now_ns):
        self.features.append(vector)
        self.feature_times.append(now_ns)
        if len(self.features) >= self.chunk_size:
            self.flush_features()

    def policy(self, record, schema):
        if self.policy_file is None:
            self.policy_file = (self.path / "policy-records.jsonl").open("w")
            (self.path / "policy-schema.json").write_text(
                json.dumps({**schema.describe(), "hash": schema.hash}, indent=2)
            )
        self.policy_file.write(json.dumps(record, default=lambda value: value.tolist()) + "\n")
        self.policy_file.flush()

    def flush_features(self):
        if self.features:
            np.savez_compressed(
                self.path / f"features-{self.chunk_index:05d}.npz",
                x=np.stack(self.features),
                observed_ns=np.array(self.feature_times, dtype=np.int64),
                schema_hash=FEATURE_HASH,
            )
            self.features.clear()
            self.feature_times.clear()
            self.chunk_index += 1

    def close(self):
        if not self.closed:
            self.write("resources", peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            self.flush_features()
            self.file.close()
            if self.policy_file:
                self.policy_file.close()
            self.closed = True
