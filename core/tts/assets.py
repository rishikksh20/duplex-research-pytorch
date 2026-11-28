"""Prepare the explicitly selected public Pocket preset once for CPU/CUDA reuse."""

import gc
import json
from importlib.resources import files
from pathlib import Path

import yaml

from core.utils.model_cache import RUNTIME_ASSETS, atomic_json, complete_record, snapshot


def prepare_mlx_pocket(record: dict) -> str:
    """Keep the converted weights in HF cache; localize config-only dependencies."""
    source = Path(record["path"])
    output = RUNTIME_ASSETS / "pocket-mlx" / record["revision"]
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text())
    # The converted snapshot already contains its weights and preset voices.
    # Remote weight references describe the source conversion, not a fallback.
    config.update(
        weights_path=None, weights_path_without_voice_cloning=None, model_path=str(output)
    )
    tokenizer = config["flow_lm"]["lookup_table"]["tokenizer_path"]
    if tokenizer.startswith("hf://"):
        raw, _, revision = tokenizer[5:].partition("@")
        org, name, filename = raw.split("/", 2)
        token_record = snapshot(f"{org}/{name}", [filename], revision or None)
        config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(
            Path(token_record["path"]) / filename
        )
    for item in record["files"]:
        path = Path(item["path"])
        relative = path.relative_to(source)
        if relative == Path("config.json"):
            continue
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and not target.exists():
            target.unlink()
        if not target.exists():
            target.symlink_to(path)
    atomic_json(output / "config.json", config)
    return str(output)


def prepare_public_pocket(voice: str = "alba") -> dict:
    from pocket_tts import TTSModel, export_model_state
    from pocket_tts.models.tts_model import DEFAULT_VARIANT

    directory = RUNTIME_ASSETS / "pocket-public" / DEFAULT_VARIANT / voice
    receipt = directory / "ready.json"
    if record := complete_record(receipt):
        return record
    directory.mkdir(parents=True, exist_ok=True)
    source = yaml.safe_load(
        files("pocket_tts").joinpath(f"config/{DEFAULT_VARIANT}.yaml").read_text()
    )
    checkpoint = source.get("weights_path_without_voice_cloning")
    if not checkpoint:
        raise ValueError("This Pocket version does not declare a public preset checkpoint")
    source.update(weights_path=checkpoint, weights_path_without_voice_cloning=None)
    references = []

    def localize(value):
        if isinstance(value, dict):
            return {key: localize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [localize(item) for item in value]
        if isinstance(value, str) and value.startswith("hf://"):
            raw, _, revision = value[5:].partition("@")
            org, name, filename = raw.split("/", 2)
            record = snapshot(f"{org}/{name}", [filename], revision or None)
            references.append({"repo_id": record["repo_id"], "revision": record["revision"]})
            return str(Path(record["path"]) / filename)
        if isinstance(value, str) and value.startswith(("https://", "http://")):
            raise ValueError("Pocket preparation requires revision-pinned HF assets")
        return value

    local = localize(source)
    config = directory / "config.yaml"
    config.write_text(yaml.safe_dump(local))
    model = TTSModel.load_model(config=str(config)).eval().requires_grad_(False)
    if not model.has_voice_cloning:
        raise RuntimeError("Pocket unexpectedly substituted its selected public checkpoint")
    voice_path = directory / "voice.safetensors"
    export_model_state(model.get_state_for_audio_prompt(voice), str(voice_path))
    del model
    gc.collect()
    dependencies = [config, voice_path]

    def collect(value):
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str) and Path(value).is_file():
            dependencies.append(Path(value))

    collect(local)
    record = {
        "config_path": str(config),
        "voice": str(voice_path),
        "references": references,
        "files": [{"path": str(path), "bytes": path.stat().st_size} for path in dependencies],
    }
    atomic_json(receipt, record)
    return record
