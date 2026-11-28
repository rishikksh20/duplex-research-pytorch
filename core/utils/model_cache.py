"""Device-independent, revision-pinned Hugging Face downloads for the local demo."""

import hashlib
import json
import os
import uuid
from pathlib import Path

from huggingface_hub import HfApi, constants, snapshot_download

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ASSETS = ROOT / "assets" / "runtime"
MODEL_FILES = [
    "*.json",
    "*.jinja",
    "*.safetensors",
    "**/*.safetensors",
    "*.txt",
    "*.model",
    "*.npz",
    "*.tiktoken",
]


def hub_cache() -> str:
    # Honor explicit HF settings, and reuse assets from the earlier demo setup.
    if os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE"):
        return constants.HF_HUB_CACHE
    project_cache = ROOT / "assets" / "hf-cache" / "hub"
    return str(project_cache) if project_cache.is_dir() else constants.HF_HUB_CACHE


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def complete_record(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text())
        if record["files"] and all(
            Path(file["path"]).is_file() and Path(file["path"]).stat().st_size == file["bytes"]
            for file in record["files"]
        ):
            return record
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def snapshot(repo_id: str, patterns: list[str] | None = None, revision: str | None = None) -> dict:
    """Reuse completed snapshots offline; HF handles blob deduplication and download locks."""
    patterns = MODEL_FILES if patterns is None else patterns
    identity = json.dumps([repo_id, revision, patterns, hub_cache()])
    key = hashlib.sha256(identity.encode()).hexdigest()
    receipt = RUNTIME_ASSETS / "snapshots" / f"{key}.json"
    if record := complete_record(receipt):
        return {**record, "cached": True}
    commit = HfApi().model_info(repo_id, revision=revision).sha
    path = Path(
        snapshot_download(repo_id, revision=commit, allow_patterns=patterns, cache_dir=hub_cache())
    )
    # Record only the requested files, including sidecars; devices never enter this key.
    files = sorted({file for pattern in patterns for file in path.glob(pattern) if file.is_file()})
    if not files or not any(
        file.suffix in {".safetensors", ".npz", ".model", ".json"} for file in files
    ):
        raise ValueError(f"No usable model assets were downloaded for {repo_id}")
    record = {
        "repo_id": repo_id,
        "revision": commit,
        "path": str(path.resolve()),
        "files": [{"path": str(file.absolute()), "bytes": file.stat().st_size} for file in files],
    }
    atomic_json(receipt, record)
    return {**record, "cached": False}
