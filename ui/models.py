"""Small, explicit model catalog and device selection for the configuration-free UI."""

import importlib.util
from typing import Literal

from pydantic import BaseModel, ConfigDict

from core.config import Config, merge
from core.tts.assets import prepare_mlx_pocket, prepare_public_pocket
from core.utils.model_cache import snapshot
from core.utils.platforms import (
    accelerator_info,
    mlx_available,
    validate_mlx,
    validate_torch_device,
)

CATALOG = {
    "asr": {
        "whisper-tiny.en": {
            "label": "Whisper tiny.en · local, phrase buffered",
            "torch": "openai/whisper-tiny.en",
            "mlx": "mlx-community/whisper-tiny.en-mlx",
        },
        "nemotron-0.6b": {
            "label": "Nemotron · 0.6B English · streaming 80 ms",
            "torch": "nvidia/nemotron-speech-streaming-en-0.6b",
            "revision": "ebe59e5a817142986528bbbee5dba8db7b38ed50",
        },
    },
    "llm": {
        "qwen-0.5b": {
            "label": "Qwen 2.5 · 0.5B Instruct",
            "torch": "Qwen/Qwen2.5-0.5B-Instruct",
            "mlx": "Qwen/Qwen2.5-0.5B-Instruct",
        },
        "lfm3-1.7b": {
            "label": "Liquid LFM3 · 1.7B · streamed replies",
            "torch": "LiquidAI/LFM3-1.7B",
            "revision": "1da06bec6a819da10b54c67e5c90972b46d81871",
        },
    },
    "tts": {
        "pocket": {
            "label": "Pocket TTS · public Alba preset",
            "torch": "kyutai/pocket-tts-without-voice-cloning",
            "mlx": "mlx-community/pocket-tts",
        },
    },
}


class ComponentChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    device: Literal["cpu", "cuda", "mlx"]


class ModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asr: ComponentChoice
    llm: ComponentChoice
    tts: ComponentChoice


def catalog():
    hardware = accelerator_info()
    torch = hardware["torch_installed"]
    mlx = mlx_available()
    devices = {
        "cpu": {"available": torch, "reason": "" if torch else "Install the models extra."},
        "cuda": {
            "available": bool(hardware["cuda_available"]),
            "reason": ""
            if hardware["cuda_available"]
            else "No working NVIDIA CUDA device in server PyTorch.",
        },
        "mlx": {
            "available": mlx,
            "reason": "" if mlx else "Requires Apple Silicon and the mlx extra.",
        },
    }
    preferred = "cuda" if devices["cuda"]["available"] else "mlx" if mlx else "cpu"
    return {
        "devices": devices,
        "models": {
            name: [
                {
                    "id": key,
                    "label": item["label"],
                    "devices": ["cpu", "cuda", *(["mlx"] if "mlx" in item else [])],
                }
                for key, item in values.items()
            ]
            for name, values in CATALOG.items()
        },
        "defaults": {
            name: {"model": next(iter(values)), "device": "cpu" if name == "tts" else preferred}
            for name, values in CATALOG.items()
        },
        "note": (
            "Nemotron streams 80 ms audio chunks; complete words arrive when decoded. "
            "Whisper is phrase buffered. Neither exposes Kyutai semantic VAD here. "
            "Nemotron and LFM3 currently support CPU/CUDA in this demo. "
            "CPU/CUDA share weights. MLX speech formats are cached separately. "
            "Pocket MLX/CUDA are experimental."
        ),
    }


def validate_selection(selection: ModelSelection):
    # Validate every component before any network request or model download.
    import torch

    for name in CATALOG:
        choice = getattr(selection, name)
        if choice.model not in CATALOG[name]:
            raise ValueError(f"Unsupported {name} model: {choice.model}")
        if choice.device == "mlx":
            if "mlx" not in CATALOG[name][choice.model]:
                raise ValueError(f"{choice.model} has no verified MLX adapter; select CPU/CUDA")
            validate_mlx()
        else:
            validate_torch_device(torch, choice.device)
    if not importlib.util.find_spec("pocket_tts"):
        raise ValueError("Install the models extra before preparing Pocket TTS")


def prepare_selection(base: Config, selection: ModelSelection, progress) -> Config:
    validate_selection(selection)
    models = {}
    for name in CATALOG:
        choice = getattr(selection, name)
        item = CATALOG[name][choice.model]
        is_mlx = choice.device == "mlx"
        device = "cuda:0" if choice.device == "cuda" else choice.device
        repo = item["mlx" if is_mlx else "torch"]
        progress(
            f"Preparing {name.upper()}: {item['label']} on {choice.device}. Reusing cached files."
        )
        if name == "tts" and not is_mlx:
            assets = prepare_public_pocket()
            models[name] = {
                "provider": "pocket",
                "id": repo,
                "device": device,
                "config_path": assets["config_path"],
                "voice": assets["voice"],
            }
            continue
        revision = item.get("revision")
        record = snapshot(repo, revision=revision) if revision else snapshot(repo)
        provider = (
            {"asr": "mlx_whisper", "llm": "mlx", "tts": "pocket_mlx"}
            if is_mlx
            else {"asr": "whisper", "llm": "hf"}
        )[name]
        if name == "asr" and choice.model == "nemotron-0.6b":
            provider = "nemotron"
        models[name] = {
            "provider": provider,
            "id": repo,
            "device": device,
            "revision": record["revision"],
            "checkpoint_path": record["path"],
        }
        if name == "asr":
            models[name].update(semantic_vad={"enabled": False}, silence_ms=640)
            if provider == "nemotron":
                # Close the final decoded word before the separate 640 ms floor
                # rule can commit a draft made from an incomplete utterance.
                models[name].update(streaming_chunk_ms=80, nominal_delay_ms=80, silence_ms=240)
        elif name == "llm":
            models[name].update(
                dtype="auto",
                context=2048,
                max_new_tokens=64,
                temperature=0,
                local_files_only=True,
                trust_remote_code=False,
                attn_implementation=None if is_mlx else "sdpa",
                system_prompt="You are a helpful voice assistant. Answer in one short sentence.",
            )
            if choice.model == "lfm3-1.7b":
                models[name].update(enable_thinking=False, repetition_penalty=1.1)
        elif name == "tts":
            from pathlib import Path

            # Pin the selected preset sidecar too; do not fetch a different upstream voice.
            voice = Path(record["path"]) / "embeddings" / "alba.safetensors"
            if not voice.is_file():
                raise ValueError("Selected MLX Pocket checkpoint lacks its Alba voice sidecar")
            models[name]["voice"] = str(voice)
            models[name]["checkpoint_path"] = prepare_mlx_pocket(record)
    settings = base.model_dump()
    # Interactive runs prepare their own local assets; strict research YAML remains separate.
    settings["models"] = {"acoustic": {"provider": "energy", "device": "cpu"}, **models}
    settings["assets"] = {"manifest": None, "require_manifest": False}
    settings["language"] = "en"
    settings["audio"] = {"aec": "browser"}
    # Pocket needs prosodic context. Reinitializing it every two words creates
    # repeated sentence-final pauses even when synthesis is faster than real time.
    # Keep the larger text window bounded; speculative audio remains disabled.
    settings["buffers"] = {**settings["buffers"], "text_lead_ms": 4000, "draft_tokens": 64}
    return Config.model_validate(merge(settings, {"transport": {"type": "websocket"}}))
