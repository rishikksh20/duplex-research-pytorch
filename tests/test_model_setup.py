import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.asr.whisper import WhisperASR
from core.config import ASRConfig, Config, load_config
from core.utils import model_cache
from ui.models import ModelSelection, prepare_selection


def selection(asr="cpu", llm="cpu", tts="cpu"):
    return ModelSelection.model_validate(
        {
            "asr": {"model": "whisper-tiny.en", "device": asr},
            "llm": {"model": "qwen-0.5b", "device": llm},
            "tts": {"model": "pocket", "device": tts},
        }
    )


def test_snapshot_reuses_pinned_files_offline_and_repairs_incomplete_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(model_cache, "RUNTIME_ASSETS", tmp_path / "receipts")
    monkeypatch.setattr(model_cache, "hub_cache", lambda: str(tmp_path / "hub"))
    calls = []

    class API:
        def model_info(self, repo, revision=None):
            calls.append((repo, revision))
            return SimpleNamespace(sha="a" * 40)

    def download(repo, **kwargs):
        assert kwargs["revision"] == "a" * 40
        root = tmp_path / "snapshot"
        root.mkdir(exist_ok=True)
        (root / "config.json").write_text("{}")
        (root / "model.safetensors").write_bytes(b"checkpoint")
        return str(root)

    monkeypatch.setattr(model_cache, "HfApi", API)
    monkeypatch.setattr(model_cache, "snapshot_download", download)
    first = model_cache.snapshot("demo/model")
    second = model_cache.snapshot("demo/model")
    assert not first["cached"] and second["cached"]
    assert first["path"] == second["path"] and len(calls) == 1
    Path(first["path"], "model.safetensors").unlink()
    repaired = model_cache.snapshot("demo/model")
    assert not repaired["cached"] and len(calls) == 2


def test_device_choices_share_torch_snapshots_without_yaml_or_worker(tmp_path, monkeypatch):
    monkeypatch.setattr("ui.models.validate_selection", lambda selected: None)
    monkeypatch.setattr(
        "ui.models.snapshot", lambda repo: {"path": str(tmp_path / repo), "revision": "a" * 40}
    )
    monkeypatch.setattr(
        "ui.models.prepare_public_pocket",
        lambda: {"config_path": "local-pocket", "voice": "local-alba"},
    )
    cpu = prepare_selection(Config(), selection(), lambda message: None)
    gpu = prepare_selection(Config(), selection(asr="cuda", llm="cuda"), lambda message: None)
    assert cpu.models.asr.provider == gpu.models.asr.provider == "whisper"
    assert cpu.models.asr.checkpoint_path == gpu.models.asr.checkpoint_path
    assert cpu.models.llm.checkpoint_path == gpu.models.llm.checkpoint_path
    assert gpu.models.asr.device == gpu.models.llm.device == "cuda:0"
    assert gpu.models.tts.device == "cpu" and not gpu.assets.require_manifest
    assert gpu.buffers.text_lead_ms == 4000 and gpu.buffers.draft_tokens == 64
    assert not gpu.models.asr.worker.command
    assert gpu.models.llm.local_files_only and not gpu.models.llm.trust_remote_code


def test_invalid_or_unavailable_selection_never_downloads(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("ui.models.snapshot", lambda *args: pytest.fail("Unexpected download"))
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        prepare_selection(Config(), selection(llm="cuda"), lambda message: None)
    invalid = selection()
    invalid.asr.model = "unreviewed/custom-code"
    with pytest.raises(ValueError, match="Unsupported asr model"):
        prepare_selection(Config(), invalid, lambda message: None)


async def test_local_asr_keeps_all_capture_and_reports_only_real_window_bounds():
    adapter = WhisperASR(ASRConfig(provider="whisper", device="cpu", window_s=1), capacity=8)
    consumed = []
    adapter._load = lambda: None

    def transcribe(pcm, stop):
        consumed.extend(pcm.tolist())
        return "Hello."

    adapter._transcribe = transcribe
    await adapter.start()

    async def collect():
        return [event async for event in adapter.events()]

    reader = asyncio.create_task(collect())
    try:
        for i in range(100):
            await adapter.push(np.full(480, 0.02, dtype=np.float32), i * 480)
        await adapter.finish()
        events = await reader
        assert len(consumed) == 48000 and adapter.received_samples == 48000
        assert [event.metadata["audio_start_sample"] for event in events] == [0, 24000]
        assert [event.metadata["audio_end_sample"] for event in events] == [24000, 48000]
        assert all(event.start_sample is None and not event.probabilities for event in events)
        assert all(event.observed_ns <= time.monotonic_ns() for event in events)
        assert not adapter.capabilities.word_alignment
        assert not adapter.capabilities.semantic_vad
        assert not await adapter.request_flush(24000)
    finally:
        await adapter.close()


async def test_local_asr_quiet_audio_is_accounted_for_and_gap_is_rejected():
    adapter = WhisperASR(ASRConfig(provider="whisper", device="cpu", window_s=1))
    adapter._load = lambda: None
    adapter._transcribe = lambda *args: pytest.fail("Quiet window should not hallucinate speech")
    await adapter.start()
    try:
        await adapter.push(np.zeros(480, dtype=np.float32), 0)
        with pytest.raises(ValueError, match="gap"):
            await adapter.push(np.zeros(480, dtype=np.float32), 960)
        await adapter.finish()
        event = await anext(adapter.events())
        assert event.kind == "window" and event.metadata["quiet_window"]
        assert event.metadata["audio_end_sample"] == 480
    finally:
        await adapter.close()


def test_missing_legacy_config_explains_the_new_launch(tmp_path):
    with pytest.raises(ValueError, match="inference.py --ui"):
        load_config([tmp_path / "resolved-pocket.yaml"])


def test_prepare_endpoint_reports_progress_and_uses_fresh_selection(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ui.server import create_app

    def prepare(config, selected, progress):
        progress("Reusing cached checkpoints")
        return Config.model_validate({"models": {"asr": {"provider": "whisper", "device": "cpu"}}})

    monkeypatch.setattr("ui.server.prepare_selection", prepare)
    with TestClient(create_app(Config(), interactive=True)) as client:
        status = client.get("/api/status").json()
        assert status["interactive"] and status["microphone_available"]
        assert "--config" not in status["launch_command"]
        assert (
            client.post(
                "/api/models/prepare",
                json=selection().model_dump(),
                headers={"Origin": "https://elsewhere.example"},
            ).status_code
            == 403
        )
        response = client.post("/api/models/prepare", json=selection().model_dump())
        assert response.status_code == 200
        job_id = response.json()["id"]
        for _ in range(100):
            job = client.get(f"/api/models/preparation/{job_id}").json()
            if job["state"] != "preparing":
                break
            time.sleep(0.01)
        assert job["state"] == "ready"
        assert job["models"]["asr"]["provider"] == "whisper"
        with client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "start", "mode": "microphone", "prepared_id": "stale"})
            assert "Prepare" in socket.receive_json()["message"]


def test_new_native_provider_device_mismatches_fail():
    from pydantic import ValidationError

    for component, provider in (("asr", "mlx_whisper"), ("llm", "mlx"), ("tts", "pocket_mlx")):
        with pytest.raises(ValidationError, match="requires device=mlx"):
            Config.model_validate({"models": {component: {"provider": provider, "device": "cpu"}}})


async def test_leading_quiet_does_not_split_a_short_question():
    adapter = WhisperASR(ASRConfig(provider="whisper", device="cpu"))
    adapter._load = lambda: None
    recognized = []

    def transcribe(pcm, stop):
        recognized.append(pcm.copy())
        return "What is two plus two?"

    adapter._transcribe = transcribe
    await adapter.start()

    async def collect():
        return [event async for event in adapter.events()]

    reader = asyncio.create_task(collect())
    try:
        for i in range(400):
            pcm = np.full(480, 0.02 if 250 <= i < 350 else 0, dtype=np.float32)
            await adapter.push(pcm, i * 480)
        await adapter.finish()
        events = await reader
        assert len(recognized) == 1
        assert np.count_nonzero(recognized[0]) == 48000
        assert events[0].metadata["audio_start_sample"] == 0
        assert events[-1].metadata["audio_end_sample"] == 192000
        assert all(
            left.metadata["audio_end_sample"] == right.metadata["audio_start_sample"]
            for left, right in zip(events, events[1:], strict=False)
        )
    finally:
        await adapter.close()


def test_mlx_pocket_localizes_tokenizer_and_links_weights_without_gated_fallback(
    tmp_path, monkeypatch
):
    from core.tts import assets

    source = tmp_path / "hf" / "snapshot"
    source.mkdir(parents=True)
    (source / "model.safetensors").write_bytes(b"converted-weights")
    (source / "config.json").write_text(
        json.dumps(
            {
                "flow_lm": {
                    "lookup_table": {
                        "tokenizer_path": "hf://kyutai/public/tokenizer.model@" + "a" * 40
                    }
                },
                "weights_path": "hf://kyutai/gated/weights.safetensors",
            }
        )
    )
    token_root = tmp_path / "tokenizer"
    token_root.mkdir()
    (token_root / "tokenizer.model").write_bytes(b"tokenizer")
    calls = []

    def download(repo, patterns, revision):
        calls.append(repo)
        assert repo == "kyutai/public" and revision == "a" * 40
        return {"path": str(token_root)}

    monkeypatch.setattr(assets, "RUNTIME_ASSETS", tmp_path / "runtime")
    monkeypatch.setattr(assets, "snapshot", download)
    record = {
        "path": str(source),
        "revision": "b" * 40,
        "files": [{"path": str(path)} for path in source.iterdir()],
    }
    output = Path(assets.prepare_mlx_pocket(record))
    config = json.loads((output / "config.json").read_text())
    assert config["weights_path"] is None
    assert Path(config["flow_lm"]["lookup_table"]["tokenizer_path"]).is_file()
    assert (output / "model.safetensors").is_symlink()
    assert (output / "model.safetensors").resolve() == source / "model.safetensors"
    assert calls == ["kyutai/public"]


async def test_mlx_llm_cancellation_closes_native_generator(monkeypatch):
    from core.config import LLMConfig
    from core.llm.mlx import MLXLLM

    closed = threading.Event()

    def generate(*args, **kwargs):
        try:
            while True:
                yield SimpleNamespace(text="word ")
        finally:
            closed.set()

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=generate))
    monkeypatch.setitem(
        sys.modules, "mlx_lm.sample_utils", SimpleNamespace(make_sampler=lambda **kw: None)
    )
    adapter = MLXLLM(LLMConfig(provider="mlx", device="mlx"))
    adapter.model = object()
    adapter.tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kw: [1])
    try:
        async for chunk in adapter.stream([{"role": "user", "content": "Hello"}], 1, 8):
            assert chunk == "word "
            await adapter.cancel(1)
        assert closed.is_set()
        assert [chunk async for chunk in adapter.stream([], 1, 8)] == []
    finally:
        await adapter.close()


async def test_mlx_whisper_releases_upstream_live_model_cache_after_session(monkeypatch):
    model = object()
    holder = SimpleNamespace(model=model, model_path="local-checkpoint")
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", SimpleNamespace(ModelHolder=holder))
    adapter = WhisperASR(ASRConfig(provider="mlx_whisper", device="mlx"))
    adapter.model = model
    await adapter.close()
    assert holder.model is None and holder.model_path is None
    assert adapter.model is None


def test_preparation_runs_off_loop_and_rejects_overlapping_work(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ui.server import create_app

    entered, release = threading.Event(), threading.Event()

    def prepare(config, selected, progress):
        entered.set()
        assert release.wait(5)
        return Config()

    monkeypatch.setattr("ui.server.prepare_selection", prepare)
    with TestClient(create_app(Config(), interactive=True)) as client:
        try:
            response = client.post("/api/models/prepare", json=selection().model_dump())
            assert entered.wait(2)
            assert client.get("/api/status").status_code == 200
            assert (
                client.post("/api/models/prepare", json=selection().model_dump()).status_code == 409
            )
            status = client.get("/api/models/preparation/" + response.json()["id"]).json()
            assert status["state"] == "preparing"
        finally:
            release.set()
