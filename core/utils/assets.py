"""Asset provenance and startup verification, independent of model loading."""

import hashlib
import json
import re
from pathlib import Path

import yaml

from core.config import Config


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(config: Config):
    if config.assets.manifest is None:
        if config.assets.require_manifest:
            raise ValueError("This profile requires assets.manifest; run script.prepare_assets")
        return
    manifest = json.loads(config.assets.manifest.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported asset manifest version")
    for asset in manifest["files"]:
        if sha256(asset["path"]) != asset["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {asset['path']}")
    for name, model in (("asr", config.models.asr), ("llm", config.models.llm)):
        if model.provider == "mock":
            continue
        record = manifest["models"].get(name, {})
        expected_id = (
            model.artifact if name == "asr" and model.provider == "kyutai_rust" else model.id
        )
        if record.get("repo_id") != expected_id or record.get("revision") != model.revision:
            raise ValueError(f"{name}: configured identity/revision differs from manifest")
        if not re.fullmatch(r"[0-9a-f]{40}", model.revision or ""):
            raise ValueError(f"{name}: resolve revision to an immutable commit")
    if config.assets.require_manifest and config.models.tts.provider == "pocket":
        if not config.models.tts.config_path or not Path(config.models.tts.voice).is_file():
            raise ValueError(
                "Reproducible Pocket runs require a local config and local voice asset"
            )
        paths = {str(Path(item["path"]).resolve()) for item in manifest["files"]}
        for path in (config.models.tts.config_path, config.models.tts.voice):
            if str(Path(path).resolve()) not in paths:
                raise ValueError(f"Pocket asset absent from manifest: {path}")

        def verify_pocket(value):
            if isinstance(value, dict):
                for item in value.values():
                    verify_pocket(item)
            elif isinstance(value, list):
                for item in value:
                    verify_pocket(item)
            elif isinstance(value, str):
                if value.startswith(("hf://", "https://", "http://")):
                    raise ValueError("Pocket config contains an unresolved remote asset")
                if Path(value).is_file() and str(Path(value).resolve()) not in paths:
                    raise ValueError(f"Pocket dependency absent from manifest: {value}")

        verify_pocket(yaml.safe_load(Path(config.models.tts.config_path).read_text()))
    if config.models.acoustic.provider == "vap":
        paths = {str(Path(item["path"]).resolve()) for item in manifest["files"]}
        if str(config.models.acoustic.checkpoint.resolve()) not in paths:
            raise ValueError("VAP checkpoint absent from asset manifest")
    if config.assets.require_manifest and Path("uv.lock").is_file():
        if manifest.get("dependency_lock_sha256") != sha256("uv.lock"):
            raise ValueError("uv.lock differs from asset manifest; prepare a new manifest")
