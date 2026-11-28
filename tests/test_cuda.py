import sys
import threading
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from core.config import Config, LLMConfig, TTSConfig, load_config
from core.llm.huggingface import HuggingFaceLLM
from core.tts.pocket import PocketTTS, validate_pocket_device
from core.utils.platforms import (
    accelerator_info,
    cuda_memory_stats,
    host_profile,
    resolve_torch_dtype,
    validate_torch_device,
)
from core.utils.tensors import move_tensors


class FakeCuda:
    def __init__(self):
        self.index = 0

    def is_available(self):
        return True

    def current_device(self):
        return self.index

    def device_count(self):
        return 2

    @contextmanager
    def device(self, device):
        old = self.index
        self.index = int(str(device).split(":")[-1])
        try:
            yield
        finally:
            self.index = old

    def is_bf16_supported(self, *, including_emulation=True):
        assert including_emulation is False
        return self.index == 1

    def get_device_capability(self, index=None):
        return (8, 0) if (self.index if index is None else index) == 1 else (7, 5)

    def get_device_properties(self, index):
        return SimpleNamespace(name=f"Simulated NVIDIA {index}", total_memory=8 * 1024**3)

    def get_device_name(self, index):
        return self.get_device_properties(index).name

    def memory_allocated(self, index):
        return index + 100

    def max_memory_allocated(self, index):
        return index + 200


def fake_torch():
    return SimpleNamespace(
        __version__="test",
        version=SimpleNamespace(cuda="test-runtime"),
        cuda=FakeCuda(),
        no_grad=nullcontext,
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        is_tensor=lambda value: False,
    )


def test_linux_profiles_preserve_models_and_mac_defaults():
    baseline = load_config(["configs/local.yaml", "configs/linux-cuda.yaml"])
    all_cuda = load_config(
        ["configs/local.yaml", "configs/linux-cuda.yaml", "configs/linux-cuda-tts.yaml"]
    )
    assert baseline.models.asr.device == "cuda"
    assert baseline.models.llm.device == "cuda:0" and baseline.models.llm.dtype == "auto"
    assert baseline.models.tts.device == "cpu"
    assert all_cuda.models.tts.device == "cuda:0"
    assert baseline.models.llm.id == load_config(["configs/local.yaml"]).models.llm.id
    demo = load_config(
        ["configs/local.yaml", "configs/linux-cuda.yaml", "configs/demo-linux-cuda.yaml"]
    )
    assert demo.models.llm.id == load_config(["configs/demo-macos.yaml"]).models.llm.id
    assert demo.models.llm.attn_implementation == "sdpa"
    mac = load_config(["configs/local.yaml", "configs/macos-metal.yaml"])
    assert mac.models.llm.device == "mps" and mac.models.llm.dtype == "float16"
    assert mac.models.tts.device == "cpu"
    cpu = load_config(["configs/local.yaml", "configs/linux-cuda-tts.yaml", "configs/cpu.yaml"])
    assert cpu.models.tts.device == cpu.models.asr.device == cpu.models.llm.device == "cpu"


def test_precision_is_chosen_on_the_requested_gpu_without_emulation():
    torch = fake_torch()
    assert resolve_torch_dtype(torch, "auto", "cuda:0") == "float16"
    assert resolve_torch_dtype(torch, "auto", "cuda:1") == "bfloat16"
    assert torch.cuda.index == 0
    with pytest.raises(RuntimeError, match="bfloat16"):
        resolve_torch_dtype(torch, "bfloat16", "cuda:0")
    assert resolve_torch_dtype(torch, "auto", "cpu") == "float32"
    assert resolve_torch_dtype(torch, "auto", "mps") == "float16"
    with pytest.raises(RuntimeError, match="does not exist"):
        validate_torch_device(torch, "cuda:5")


@pytest.mark.parametrize("device", ["mps", "cuda:bad", "cuda:-1", "auto"])
def test_tts_rejects_unsupported_device_syntax(device):
    with pytest.raises(ValidationError):
        TTSConfig(device=device)


def test_owned_asr_worker_cannot_claim_cuda_with_cpu_flag():
    with pytest.raises(ValidationError, match="--cpu"):
        Config.model_validate(
            {
                "models": {
                    "asr": {
                        "provider": "kyutai_rust",
                        "device": "cuda",
                        "worker": {"command": ["moshi-server", "worker", "--cpu"]},
                    }
                }
            }
        )


def test_hardware_detection_recommends_cuda_without_claiming_asr_verification(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    probe = accelerator_info.__wrapped__()
    assert probe["cuda_available"] and len(probe["devices"]) == 2
    assert [gpu["native_bfloat16"] for gpu in probe["devices"]] == [False, True]
    monkeypatch.setattr("core.utils.platforms.platform.system", lambda: "Linux")
    config = load_config(["configs/local.yaml", "configs/linux-cuda.yaml"])
    profile = host_profile(config, probe)
    assert profile["recommended_overlay"] == "configs/linux-cuda.yaml"
    assert "cannot verify" in profile["asr_device_source"]
    assert config.models.llm.device == "cuda:0"


def test_gpu_stats_include_tts_gpu_and_deduplicate_shared_devices():
    stats = cuda_memory_stats(fake_torch(), ["cuda:1", "cuda:1", "cpu"])
    assert len(stats) == 1 and stats[0]["device_index"] == 1
    assert stats[0]["allocated_bytes"] == 101


def test_hf_loader_applies_resolved_precision_and_sdpa(monkeypatch):
    torch = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    kwargs_seen = {}

    class Model:
        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def requires_grad_(self, value):
            assert value is False
            return self

    def load_model(model_id, **kwargs):
        kwargs_seen.update(kwargs)
        return Model()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
        ),
    )
    adapter = HuggingFaceLLM(LLMConfig(device="cuda:1", dtype="auto", attn_implementation="sdpa"))
    adapter._load()
    assert kwargs_seen["torch_dtype"] == "bfloat16"
    assert kwargs_seen["attn_implementation"] == "sdpa"
    assert adapter.capabilities.device == "cuda:1"
    assert adapter.runtime_details["dtype"] == "bfloat16"


async def test_pocket_moves_model_before_voice_and_forwards_stop_event(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    calls = []
    stop_events = []

    class Chunk:
        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            calls.append("cpu_output")
            return self

        def numpy(self):
            return np.zeros(480, dtype=np.float32)

    class Model:
        has_voice_cloning = True
        device = "cpu"
        sample_rate = 24000

        def eval(self):
            return self

        def requires_grad_(self, value):
            assert not value
            return self

        def to(self, device):
            self.device = device
            calls.append(("to", device))
            return self

        def get_state_for_audio_prompt(self, voice):
            calls.append(("voice", self.device))
            return {"device": self.device, "mutable": []}

        def parameters(self):
            return iter([SimpleNamespace(device=self.device)])

        def generate_audio_stream(self, voice, phrase, *, stop=None, copy_state=True):
            assert voice["device"] == self.device
            assert isinstance(stop, threading.Event) and copy_state is False
            stop_events.append(stop)
            voice["mutable"].append("changed")
            yield Chunk()

    monkeypatch.setitem(
        sys.modules,
        "pocket_tts",
        SimpleNamespace(TTSModel=SimpleNamespace(load_model=lambda **kwargs: Model())),
    )
    adapter = PocketTTS(TTSConfig(device="cuda:0"))
    adapter._load()
    assert calls[:2] == [("to", "cuda:0"), ("voice", "cuda:0")]
    assert adapter.capabilities.device == "cuda:0"
    try:
        chunks = [chunk async for chunk in adapter.stream("Hello.", 1)]
        assert chunks[0].shape == (480,)
        assert adapter.voice["mutable"] == [] and stop_events
        assert "cpu_output" in calls
    finally:
        await adapter.close()


def test_cuda_tts_fails_before_loading_weights_when_unavailable(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        PocketTTS(TTSConfig(device="cuda:0"))._load()


def test_pocket_rejects_cuda_index_lost_by_pinned_backend():
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        validate_pocket_device(fake_torch(), "cuda:1")


def test_nested_voice_tensor_transfer_on_real_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Real CUDA device is required for the voice cache transfer check")
    state = {
        "layer": {
            "cache": torch.ones(2, dtype=torch.float32),
            "offset": torch.zeros(1, dtype=torch.int64),
        },
        "nested": [torch.ones(1), (torch.ones(1),)],
        "metadata": "alba",
    }
    moved = move_tensors(state, "cuda:0")
    assert str(moved["layer"]["cache"].device) == "cuda:0"
    assert moved["layer"]["offset"].dtype == torch.int64
    assert moved["nested"][1][0].is_cuda
    assert moved["metadata"] == "alba" and not state["layer"]["cache"].is_cuda
