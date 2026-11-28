"""Inspect local CUDA readiness and selected devices without downloading weights."""

import argparse
import importlib
import json

from core.config import Config, load_config
from core.tts.pocket import validate_pocket_device
from core.utils.platforms import (
    host_profile,
    resolve_torch_dtype,
    validate_mlx,
    validate_torch_device,
)


def check(config: Config, *, probe_tensors: bool = False) -> dict:
    host = host_profile(config)
    info = host["accelerators"]
    report = {"host": host, "specialists": {}, "errors": []}
    report["specialists"]["asr"] = {
        "provider": config.models.asr.provider,
        "requested_device": config.models.asr.device,
        "verified": False,
        "note": (
            "External Candle worker: build with CUDA, omit --cpu, "
            "and verify its GPU process separately."
        )
        if config.models.asr.provider == "kyutai_rust"
        else "Mock provider; no accelerator inference.",
    }
    local_models = [("llm", config.models.llm), ("tts", config.models.tts)]
    if config.models.asr.provider in {"whisper", "mlx_whisper"}:
        local_models.append(("asr", config.models.asr))
    for name, model in local_models:
        record = {"provider": model.provider, "requested_device": model.device}
        report["specialists"][name] = record
        if model.provider == "mock":
            record["note"] = "Mock provider; no accelerator inference."
            continue
        try:
            if model.device == "mlx":
                validate_mlx()
                record.update(device_available=True, model_validated=False)
                continue
            if not info["torch_installed"]:
                raise RuntimeError("PyTorch is not installed; install the models extra")
            torch = importlib.import_module("torch")
            if name == "tts":
                validate_pocket_device(torch, model.device)
            else:
                validate_torch_device(torch, model.device)
            record["device_available"] = True
            if name == "llm":
                record["resolved_dtype"] = resolve_torch_dtype(torch, model.dtype, model.device)
            elif name == "asr":
                record["resolved_dtype"] = resolve_torch_dtype(torch, "auto", model.device)
            if probe_tensors and model.device.startswith("cuda"):
                # item() waits for completion; this tests an actual kernel, not just enumeration.
                dtype = getattr(torch, record.get("resolved_dtype", "float32"))
                with torch.no_grad():
                    tensor = torch.ones((16, 16), device=model.device, dtype=dtype)
                    record["tensor_probe"] = float((tensor @ tensor).mean().item())
            record["model_validated"] = False
        except Exception as exc:
            record["device_available"] = False
            record["error"] = str(exc)
            report["errors"].append(f"{name}: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--probe-tensors", action="store_true")
    args = parser.parse_args()
    report = check(
        load_config(args.config or ["configs/local.yaml", "configs/linux-cuda.yaml"], args.set),
        probe_tensors=args.probe_tensors,
    )
    print(json.dumps(report, indent=2))
    if report["errors"] or (
        args.require_cuda and not report["host"]["accelerators"]["cuda_available"]
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
