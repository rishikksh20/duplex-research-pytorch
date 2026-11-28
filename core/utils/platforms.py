"""Host information and explicit device checks; never select a different backend."""

import importlib
import importlib.util
import platform
from functools import lru_cache

from core.config import Config


def mlx_available() -> bool:
    if platform.system() != "Darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        return False
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("mlx", "mlx_lm", "mlx_whisper", "mlx_audio")
    )


def validate_mlx():
    if not mlx_available():
        raise RuntimeError(
            "MLX requires Apple Silicon and the mlx extra. Install with "
            "uv sync --extra ui --extra models --extra mlx."
        )
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal acceleration is unavailable on this host")


@lru_cache(maxsize=1)
def accelerator_info() -> dict:
    """Probe the local Python runtime, never a remote Candle worker or model weights."""
    result = {
        "torch_installed": False,
        "cuda_available": False,
        "cuda_build": None,
        "devices": [],
        "error": None,
    }
    try:
        torch = importlib.import_module("torch")
        result.update(
            torch_installed=True,
            torch_version=torch.__version__,
            cuda_build=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
        )
        if result["cuda_available"]:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                result["devices"].append(
                    {
                        "index": index,
                        "name": props.name,
                        "total_memory_bytes": props.total_memory,
                        "compute_capability": list(torch.cuda.get_device_capability(index)),
                        "native_bfloat16": native_bfloat16(torch, f"cuda:{index}"),
                    }
                )
    except ImportError:
        result["error"] = "PyTorch is not installed; install the models extra to check CUDA."
    except Exception as exc:
        result["cuda_available"] = False
        result["error"] = f"CUDA probe failed: {exc}"
    return result


def host_profile(config: Config, accelerators: dict | None = None) -> dict:
    system = platform.system()
    machine = platform.machine()
    issues = []
    accelerators = accelerator_info() if accelerators is None else accelerators
    if system == "Darwin":
        for name, model in (
            ("LLM", config.models.llm),
            ("TTS", config.models.tts),
            ("acoustic", config.models.acoustic),
        ):
            if model.provider not in {"mock", "energy"} and model.device.startswith("cuda"):
                issues.append(
                    f"{name} selects CUDA, which macOS cannot run. Apply configs/macos.yaml."
                )
        if machine.lower() not in {"arm64", "aarch64"}:
            issues.append(
                "The locked model extra targets Apple Silicon on macOS. Intel Macs can run "
                "the mock demo; real models require a separately resolved compatible environment."
            )
    elif system == "Linux" and not accelerators["cuda_available"]:
        for name, model in (("LLM", config.models.llm), ("TTS", config.models.tts)):
            if model.provider != "mock" and model.device.startswith("cuda"):
                issues.append(
                    f"{name} requests CUDA, but local PyTorch has no usable CUDA device. "
                    "Check the NVIDIA driver/build or explicitly use configs/cpu.yaml."
                )
    overlay = (
        "configs/macos.yaml"
        if system == "Darwin"
        else "configs/linux-cuda.yaml"
        if system == "Linux" and accelerators["cuda_available"]
        else "configs/cpu.yaml"
    )
    return {
        "os": "macOS" if system == "Darwin" else system,
        "version": platform.mac_ver()[0] if system == "Darwin" else platform.release(),
        "architecture": machine,
        "python": platform.python_version(),
        "recommended_overlay": overlay,
        "accelerators": accelerators,
        "asr_device_source": (
            "Configured external worker; local PyTorch cannot verify its device."
            if config.models.asr.provider == "kyutai_rust"
            else "Local adapter; actual device is reported when the model loads."
            if config.models.asr.provider in {"whisper", "mlx_whisper"}
            else "Mock provider; no ASR accelerator inference."
        ),
        "issues": issues,
    }


def validate_torch_device(torch, device: str):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; check the NVIDIA driver and CUDA-enabled PyTorch build, or "
            "explicitly apply configs/macos.yaml on macOS or configs/cpu.yaml."
        )
    if device.startswith("cuda"):
        index = int(device.split(":", 1)[1]) if ":" in device else torch.cuda.current_device()
        if index < 0 or index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {device} does not exist in this process")
    if device.split(":", 1)[0] == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS unavailable in this PyTorch/macOS environment; explicitly select a CPU profile."
        )


def native_bfloat16(torch, device: str) -> bool:
    with torch.cuda.device(device):
        try:
            return torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            # Older supported Torch builds lack the keyword; avoid software emulation.
            return torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()


def resolve_torch_dtype(torch, requested: str, device: str) -> str:
    validate_torch_device(torch, device)
    if requested == "auto":
        if device.startswith("cuda"):
            return "bfloat16" if native_bfloat16(torch, device) else "float16"
        return "float16" if device == "mps" else "float32"
    if requested == "bfloat16" and device.startswith("cuda") and not native_bfloat16(torch, device):
        raise RuntimeError(
            "Native CUDA bfloat16 is unavailable on this device; explicitly "
            "select dtype=float16 or dtype=auto"
        )
    return requested


def cuda_memory_stats(torch, devices: list[str]) -> list[dict]:
    if not torch.cuda.is_available():
        return []
    indices = {
        int(device.split(":", 1)[1]) if ":" in device else torch.cuda.current_device()
        for device in devices
        if device.startswith("cuda")
    }
    return [
        {
            "device_index": index,
            "device": torch.cuda.get_device_name(index),
            "allocated_bytes": torch.cuda.memory_allocated(index),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
            "cuda_build": torch.version.cuda,
        }
        for index in sorted(indices)
    ]
