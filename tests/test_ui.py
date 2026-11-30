import asyncio
import json
import threading
import time

import msgpack
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from core.config import Config
from core.playback import Packet
from ui.metrics import LatencyMetrics
from ui.playback import BrowserPlayback, Outbox
from ui.protocol import MicrophoneInput, decode_pcm, encode_pcm
from ui.server import create_app


def test_pcm_roundtrip_and_invalid_samples():
    pcm = np.linspace(-1, 1, 480, dtype=np.float32)
    np.testing.assert_array_equal(decode_pcm(encode_pcm(pcm), 480), pcm)
    for value in ("invalid", encode_pcm(np.ones(481)), encode_pcm(np.full(480, np.nan))):
        with pytest.raises(ValueError):
            decode_pcm(value, 480)


async def test_browser_history_requires_ordered_render_ack():
    outbox = Outbox()
    sink = BrowserPlayback(outbox)
    played = []

    async def notify(kind, packet):
        played.append((kind, packet))

    await sink.start(notify)
    first = Packet(0, 1, 1, np.zeros(480, dtype=np.float32))
    second = Packet(0, 1, 2, np.zeros(480, dtype=np.float32), True)
    sink.enqueue(first)
    sink.enqueue(second)
    assert not played
    with pytest.raises(ValueError, match="order"):
        await sink.acknowledge({"gen_id": 0, "seq": 2})
    await sink.acknowledge({"gen_id": 0, "seq": 1})
    assert played == [("consumed", first), ("played", first)]
    with pytest.raises(ValueError):
        await sink.acknowledge({"gen_id": 0, "seq": 999})
    assert sink.flush(1) == {(0, 1)}
    priority, _, control = outbox.queue.get_nowait()
    assert priority == 0 and control["action"] == "flush"
    await sink.flushed(1)
    assert not sink.pending
    with pytest.raises(ValueError, match="Stale"):
        sink.enqueue(first)


async def test_microphone_resamples_without_gaps_or_silent_drops():
    source = MicrophoneInput(48000)

    class Receiver:
        def __init__(self):
            self.samples = 0

        async def push_audio(self, pcm, start):
            assert len(pcm) == 480 and start == self.samples
            self.samples += len(pcm)

    receiver = Receiver()
    for sequence in range(10):
        await source.push(
            {
                "version": 1,
                "seq": sequence,
                "capture_sample": sequence * 960,
                "pcm": encode_pcm(np.zeros(960, dtype=np.float32)),
            },
            receiver,
        )
    assert source.source_sample == 9600
    assert receiver.samples > 0
    with pytest.raises(ValueError, match="gap"):
        await source.push({"version": 1, "seq": 11, "capture_sample": 9600}, receiver)


def test_latency_uses_real_events_and_separates_tts_from_playout():
    metrics = LatencyMetrics()
    for event in [
        {"kind": "commit", "observed_ns": 1_000_000_000, "generation_id": 1, "segment_id": 1},
        {
            "kind": "tts_first_pcm",
            "observed_ns": 1_110_000_000,
            "available_ns": 1_100_000_000,
            "generation_id": 1,
            "segment_id": 1,
        },
    ]:
        metrics.observe(event)
    assert metrics.snapshot()["tts_first_pcm_ms"]["latest"] == 100
    assert "turn_to_playback_ack_ms" not in metrics.snapshot()


def test_ui_assets_and_metadata_do_not_load_real_models(tmp_path):
    app = create_app(Config.model_validate({"logging": {"trace_dir": tmp_path}}))
    with TestClient(app) as client:
        assert "Streaming duplex lab" in client.get("/").text
        for asset in (
            "app.js",
            "microphone.js",
            "audio-utils.js",
            "audio-timeline.js",
            "styles.css",
            "capture-worklet.js",
            "playback-worklet.js",
        ):
            assert client.get(f"/static/{asset}").status_code == 200
        status = client.get("/api/status").json()
        assert status["mode"] == "mock"
        assert not status["microphone_available"]
        assert status["scenario_available"]
        assert status["host"]["os"]
        assert status["host"]["architecture"]
        assert "real ASR" in status["microphone_reason"]
        assert "--config configs/" in status["launch_command"]
        assert "Live microphone" in client.get("/").text
        assert "Run with real ASR" in client.get("/setup").text


def test_real_microphone_metadata_exposes_worker_and_device_without_loading_models():
    from core.config import load_config

    with TestClient(
        create_app(load_config(["configs/local.yaml", "configs/macos.yaml"]))
    ) as client:
        status = client.get("/api/status").json()
        assert status["mode"] == "real"
        assert status["microphone_available"]
        assert not status["scenario_available"]
        assert status["models"]["llm"]["device"] == "cpu"
        assert status["models"]["asr"]["provider"] == "kyutai_rust"


@pytest.mark.parametrize("choice", [None, (0, 0), (320, 240)])
def test_context_and_grace_controls_reach_session_config(tmp_path, choice):
    config = Config.model_validate(
        {
            "logging": {"trace_dir": tmp_path},
            "scheduler": {"context_window_ms": 200, "barge_in_grace_ms": 80},
        }
    )
    request = {"type": "start", "mode": "scenario", "scenario": "basic"}
    if choice is not None:
        request.update(context_window_ms=choice[0], barge_in_grace_ms=choice[1])
    with TestClient(create_app(config)) as client:
        status = client.get("/api/status").json()
        assert status["context_window_ms"] == 200 and status["barge_in_grace_ms"] == 80
        with client.websocket_connect("/ws") as socket:
            socket.send_json(request)
            while True:
                message = socket.receive_json()
                assert message["type"] != "error", message
                if message["type"] == "ready":
                    from pathlib import Path

                    resolved = json.loads((Path(message["trace"]) / "config.json").read_text())
                    expected = choice if choice is not None else (200, 80)
                    assert resolved["scheduler"]["context_window_ms"] == expected[0]
                    assert resolved["scheduler"]["barge_in_grace_ms"] == expected[1]
                    socket.send_json({"type": "stop"})
                    break


def test_microphone_websocket_reaches_kyutai_and_continues_during_playback(tmp_path, monkeypatch):
    """Synthetic worker protocol + mock output; not a speech recognition measurement."""
    monkeypatch.setenv("KYUTAI_API_KEY", "test-worker-token")
    received = []

    class WorkerSocket:
        def __init__(self):
            self.events = asyncio.Queue()

        async def send(self, raw):
            packet = msgpack.unpackb(raw, raw=False)
            assert packet["type"] == "Audio"
            assert len(packet["pcm"]) == 1920
            received.append(packet["pcm"])
            if len(received) == 1:
                for event in (
                    {"type": "Word", "text": "What is two plus two?", "start_time": 0},
                    {"type": "EndWord", "stop_time": 0.08},
                ):
                    await self.events.put(msgpack.packb(event))

        def __aiter__(self):
            return self

        async def __anext__(self):
            event = await self.events.get()
            if event is None:
                raise StopAsyncIteration
            return event

        async def close(self):
            await self.events.put(None)

    async def connect(url, **kwargs):
        assert kwargs["additional_headers"]["kyutai-api-key"] == "test-worker-token"
        return WorkerSocket()

    monkeypatch.setattr("core.asr.kyutai.connect", connect)

    config = Config.model_validate(
        {"logging": {"trace_dir": tmp_path}, "models": {"asr": {"provider": "kyutai_rust"}}}
    )
    with TestClient(create_app(config)) as client:
        with client.websocket_connect("/ws") as socket:
            socket.send_json(
                {"type": "start", "mode": "microphone", "sample_rate": 48000, "silence_ms": 160}
            )
            while socket.receive_json()["type"] != "ready":
                pass
            stopped = threading.Event()
            failures = []

            def capture():
                try:
                    sequence = 0
                    while not stopped.is_set():
                        pcm = np.full(960, 0.02 if sequence < 8 else 0, dtype=np.float32)
                        socket.send_json(
                            {
                                "type": "mic",
                                "version": 1,
                                "seq": sequence,
                                "capture_sample": sequence * 960,
                                "pcm": encode_pcm(pcm),
                            }
                        )
                        sequence += 1
                        stopped.wait(0.02)
                except Exception as exc:
                    failures.append(exc)

            thread = threading.Thread(target=capture)
            thread.start()
            first_playback_capture = None
            try:
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    message = socket.receive_json()
                    assert message["type"] != "error", message
                    if message["type"] == "audio":
                        if first_playback_capture is None:
                            first_playback_capture = len(received)
                        # Simulate a render boundary while the capture thread keeps sending.
                        time.sleep(0.02)
                        socket.send_json(
                            {
                                "type": "played",
                                "gen_id": message["gen_id"],
                                "seq": message["seq"],
                            }
                        )
                    elif message["type"] == "control" and message["action"] == "flush":
                        socket.send_json({"type": "flushed", "gen_id": message["gen_id"]})
                    elif (
                        first_playback_capture is not None
                        and len(received) > first_playback_capture + 2
                    ):
                        break
                assert first_playback_capture is not None
                assert len(received) > first_playback_capture + 2
                assert not failures
            finally:
                stopped.set()
                thread.join(timeout=2)
                socket.send_json({"type": "stop"})
                from starlette.websockets import WebSocketDisconnect

                with pytest.raises(WebSocketDisconnect):
                    while True:
                        socket.receive_json()


def test_full_websocket_mock_flow_and_fresh_reconnect(tmp_path, monkeypatch):
    from core.registry import build_specialists

    prompts = []

    def recording_specialists(*args):
        models = build_specialists(*args)
        original = models.llm.stream

        async def stream(messages, gen_id, max_tokens):
            prompts.append(messages)
            async for text in original(messages, gen_id, max_tokens):
                yield text

        models.llm.stream = stream
        return models

    monkeypatch.setattr("ui.server.build_specialists", recording_specialists)
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    with TestClient(create_app(config)) as client:
        with client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "start", "mode": "scenario", "scenario": "basic"})
            kinds = set()
            packets = 0
            while True:
                message = socket.receive_json()
                assert message["type"] != "error", message
                if message["type"] == "control" and message["action"] == "flush":
                    socket.send_json({"type": "flushed", "gen_id": message["gen_id"]})
                elif message["type"] == "audio":
                    packets += 1
                    assert len(decode_pcm(message["pcm"], message["samples"])) == 480
                    socket.send_json(
                        {"type": "played", "gen_id": message["gen_id"], "seq": message["seq"]}
                    )
                elif message["type"] == "event":
                    kinds.add(message["event"]["kind"])
                elif message["type"] == "complete":
                    assert message["history"][-1]["content"] == "Four."
                    assert "tts_first_pcm_ms" in message["metrics"]
                    break
            assert packets > 0 and {"asr", "draft", "commit", "played_text"} <= kinds
            # The same socket and engine remain alive after the fixture. The
            # next request includes the first confirmed exchange in its prompt.
            socket.send_json({"type": "next_scenario", "scenario": "basic"})
            while True:
                message = socket.receive_json()
                assert message["type"] != "error", message
                if message["type"] == "control" and message["action"] == "flush":
                    socket.send_json({"type": "flushed", "gen_id": message["gen_id"]})
                elif message["type"] == "audio":
                    assert message["input_timing"]["start_sample"] >= 2400 * 24
                    socket.send_json(
                        {"type": "played", "gen_id": message["gen_id"], "seq": message["seq"]}
                    )
                elif message["type"] == "complete":
                    assert [entry["role"] for entry in message["history"]] == [
                        "user",
                        "assistant",
                        "user",
                        "assistant",
                    ]
                    break
            assert [message["role"] for message in prompts[-1]] == [
                "system",
                "user",
                "assistant",
                "user",
            ]
            assert prompts[-1][2]["content"] == "Four."
            assert len(prompts) == 2
            socket.send_json({"type": "stop"})
        # Finish disconnect teardown before starting another session.
        deadline = time.monotonic() + 2
        while client.get("/api/status").json()["busy"] and time.monotonic() < deadline:
            time.sleep(0.01)
        with client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "start", "mode": "scenario", "scenario": "not-available"})
            assert socket.receive_json()["type"] == "error"


def test_latency_is_bound_to_original_input_even_when_new_speech_arrives():
    metrics = LatencyMetrics()
    timing = {"turn_id": 1, "start_ns": 1_000_000_000, "end_ns": 1_500_000_000}
    events = [
        {
            "kind": "commit",
            "observed_ns": 1_600_000_000,
            "generation_id": 1,
            "segment_id": 1,
            "input_timing": timing,
        },
        {"kind": "capture", "observed_ns": 1_700_000_000, "user_active": True, "samples": 480},
        {
            "kind": "tts_first_pcm",
            "observed_ns": 1_810_000_000,
            "available_ns": 1_800_000_000,
            "generation_id": 1,
            "segment_id": 1,
        },
        {"kind": "played", "observed_ns": 1_900_000_000, "generation_id": 1},
        {"kind": "played", "observed_ns": 2_000_000_000, "generation_id": 1},
    ]
    for event in events:
        metrics.observe(event)
    values = metrics.snapshot()
    assert values["speech_end_to_tts_ms"]["latest"] == 300
    assert values["speech_start_to_tts_ms"]["latest"] == 800
    assert values["turn_to_playback_ack_ms"]["latest"] == 400
    assert values["turn_to_playback_ack_ms"]["count"] == 1


def test_mock_profile_rejects_fake_microphone_recognition(tmp_path):
    with TestClient(
        create_app(Config.model_validate({"logging": {"trace_dir": tmp_path}}))
    ) as client:
        with client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "start", "mode": "microphone"})
            assert "real ASR" in socket.receive_json()["message"]


def test_cross_origin_websocket_is_rejected():
    from starlette.websockets import WebSocketDisconnect

    with TestClient(create_app(Config())) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"origin": "https://unrelated.example"}):
                pass
