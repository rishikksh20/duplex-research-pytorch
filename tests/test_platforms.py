from types import SimpleNamespace

import pytest

from core.config import Config, load_config
from core.utils.platforms import host_profile, validate_torch_device


@pytest.fixture(autouse=True)
def isolate_os_tests_from_real_torch_import(monkeypatch):
    # platform.system is process-global. Importing Linux Torch while it is patched
    # to Darwin can poison Torch's one-time native initialization.
    monkeypatch.setattr(
        "core.utils.platforms.accelerator_info",
        lambda: {
            "torch_installed": False,
            "cuda_available": False,
            "devices": [],
            "cuda_build": None,
            "error": None,
        },
    )


def test_macos_overlay_keeps_real_models_and_explicit_cpu():
    config = load_config(["configs/local.yaml", "configs/macos.yaml"])
    assert config.models.asr.provider == "kyutai_rust"
    assert config.models.llm.provider == "hf"
    assert config.models.tts.provider == "pocket"
    assert config.models.llm.id == load_config(["configs/local.yaml"]).models.llm.id
    assert config.models.asr.device == config.models.llm.device == "cpu"
    assert config.models.llm.dtype == "float32"
    assert config.assets.require_manifest


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_detected_macos_explains_incompatible_devices(monkeypatch, machine):
    monkeypatch.setattr("core.utils.platforms.platform.system", lambda: "Darwin")
    monkeypatch.setattr("core.utils.platforms.platform.machine", lambda: machine)
    monkeypatch.setattr("core.utils.platforms.platform.mac_ver", lambda: ("15.0", (), ""))
    profile = host_profile(load_config(["configs/local.yaml"]))
    assert profile["os"] == "macOS"
    assert profile["architecture"] == machine
    assert profile["recommended_overlay"] == "configs/macos.yaml"
    assert any("CUDA" in issue for issue in profile["issues"])
    if machine == "x86_64":
        assert any("Intel" in issue for issue in profile["issues"])
    else:
        assert not host_profile(load_config(["configs/local.yaml", "configs/macos.yaml"]))["issues"]


def test_linux_is_detected_without_changing_configuration(monkeypatch):
    monkeypatch.setattr("core.utils.platforms.platform.system", lambda: "Linux")
    config = Config()
    assert host_profile(config)["os"] == "Linux"
    assert config.models.llm.device == "cuda"


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_unavailable_accelerator_fails_instead_of_falling_back(device):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        validate_torch_device(torch, device)
    validate_torch_device(torch, "cpu")
