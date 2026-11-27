"""Host information and explicit device checks; never select a different backend."""

import platform

from core.config import Config


def host_profile(config: Config) -> dict:
    system = platform.system()
    machine = platform.machine()
    issues = []
    if system == "Darwin":
        for name, model in (("LLM", config.models.llm), ("acoustic", config.models.acoustic)):
            if model.provider not in {"mock", "energy"} and model.device.startswith("cuda"):
                issues.append(
                    f"{name} selects CUDA, which macOS cannot run. Apply configs/macos.yaml."
                )
        if machine.lower() not in {"arm64", "aarch64"}:
            issues.append(
                "The locked model extra targets Apple Silicon on macOS. Intel Macs can run "
                "the mock demo; real models require a separately resolved compatible environment."
            )
    return {
        "os": "macOS" if system == "Darwin" else system,
        "version": platform.mac_ver()[0] if system == "Darwin" else platform.release(),
        "architecture": machine,
        "python": platform.python_version(),
        "recommended_overlay": "configs/macos.yaml" if system == "Darwin" else "configs/cpu.yaml",
        "issues": issues,
    }


def validate_torch_device(torch, device: str):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; explicitly apply configs/macos.yaml on macOS or configs/cpu.yaml."
        )
    if device.split(":", 1)[0] == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS unavailable in this PyTorch/macOS environment; explicitly select a CPU profile."
        )
