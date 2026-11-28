import asyncio
import json
import threading
import time
import weakref

import numpy as np
import pytest

from core.config import Config
from core.duplex import DuplexEngine
from core.interfaces import ASREvent
from core.llm.mock import MockLLM
from core.playback import Packet, SimulatedPlayback
from core.policy.actions import Decision
from core.registry import build_specialists
from core.state import Segment
from core.utils.replay import load_scenario, replay_scenario
from core.utils.trace import Trace
from core.utils.workers import StreamWorker


def config_at(tmp_path):
    return Config.model_validate({"logging": {"trace_dir": tmp_path}})


async def test_continuous_capture_and_played_history(tmp_path):
    config = config_at(tmp_path)
    scenario = load_scenario("data/scenarios/basic.json")
    models = build_specialists(config, scenario["events"], "Four.")
    engine = DuplexEngine(config, models)
    try:
        await engine.start()
        await replay_scenario(engine, scenario)
        await engine.finish_input()
        await engine.wait_idle(4)
        assert models.asr.received_samples == 57600
        assert engine.state.history[-1]["role"] == "assistant"
        assert engine.state.history[-1]["content"] == "Four."
        assert engine.state.user_text == ""
    finally:
        await asyncio.wait_for(engine.close(), 2)
    events = [
        json.loads(line) for line in (engine.trace.path / "events.jsonl").read_text().splitlines()
    ]
    assert any(event["kind"] == "capture" and event["during_playback"] for event in events)
    assert list(engine.trace.path.glob("features-*.npz"))


async def test_leading_space_llm_chunks_do_not_deadlock_phrase_commitment(tmp_path):
    class LeadingSpaceLLM(MockLLM):
        async def stream(self, messages, gen_id, max_tokens):
            for chunk in ("I", " am", " a", " helpful", " assistant", "."):
                await asyncio.sleep(0.01)
                if gen_id in self.cancelled:
                    break
                yield chunk

    config = config_at(tmp_path)
    scenario = load_scenario("data/scenarios/basic.json")
    models = build_specialists(config, scenario["events"])
    models.llm = LeadingSpaceLLM()
    engine = DuplexEngine(config, models)
    try:
        await engine.start()
        await replay_scenario(engine, scenario)
        await engine.finish_input()
        await engine.wait_idle(4)
        played = [item["content"] for item in engine.state.history if item["role"] == "assistant"]
        assert " ".join(played) == "I am a helpful assistant."
    finally:
        await engine.close()


def test_unfinishable_word_exhaustion_fails_instead_of_hanging(tmp_path):
    engine = DuplexEngine(config_at(tmp_path))
    engine.state.draft = "x" * 100
    with pytest.raises(RuntimeError, match="Draft budget exhausted"):
        engine._update_draft_space()


async def test_stale_pcm_rejected_and_unplayed_text_never_enters_history(tmp_path):
    engine = DuplexEngine(config_at(tmp_path))
    engine.trace = Trace(engine.config)
    engine.state.gen_id = 2
    engine.playback.active_gen = 2
    engine.state.segments[(2, 1)] = Segment(2, 1, "unheard words")
    await engine._invalidate("test")
    receipt = asyncio.get_running_loop().create_future()
    packet = Packet(2, 1, 0, np.ones(480, dtype=np.float32), True)
    await engine._reduce("pcm", (packet, receipt))
    assert receipt.result()
    assert engine.playback.queue.empty()
    assert not engine.state.history
    engine.trace.close()


async def test_partial_playback_uses_interrupted_marker(tmp_path):
    engine = DuplexEngine(config_at(tmp_path))
    engine.trace = Trace(engine.config)
    engine.state.segments[(0, 1)] = Segment(0, 1, "partly played phrase", played_samples=480)
    await engine._invalidate("yield")
    assert engine.state.history[-1]["interrupted"]
    assert engine.state.history[-1]["content"] == ""
    assert "[interrupted]" not in str(engine.state.messages("Answer briefly."))
    engine.trace.close()


async def test_future_features_fail_and_generation_has_no_tool_dispatch(tmp_path):
    engine = DuplexEngine(config_at(tmp_path))
    engine.trace = Trace(engine.config)
    with pytest.raises(ValueError, match="Future"):
        await engine._reduce("asr", ASREvent("word", time.monotonic_ns() + 1_000_000_000, "future"))
    assert not hasattr(engine, "execute_tool")
    engine.trace.close()


async def test_playback_overload_is_explicit_and_flush_isolates_generations():
    sink = SimulatedPlayback(capacity=1)
    packet = Packet(0, 1, 0, np.zeros(480, dtype=np.float32))
    sink.enqueue(packet)
    with pytest.raises(asyncio.QueueFull):
        sink.enqueue(packet)
    sink.flush(1)
    with pytest.raises(ValueError, match="Stale"):
        sink.enqueue(packet)
    assert sink.queue.empty()


async def test_worker_cancellation_unblocks_a_full_output_queue():
    worker = StreamWorker(capacity=1, timeout_s=1)

    def producer(publish, stop):
        for index in range(1000):
            publish(index)

    stream = worker.stream(1, producer)
    assert await anext(stream) == 0
    await asyncio.sleep(0.02)
    worker.cancel(1)
    await asyncio.wait_for(stream.aclose(), 2)
    assert not worker.poisoned
    assert not worker.stops


async def test_worker_close_joins_producer_before_model_state_can_be_released():
    worker = StreamWorker(capacity=1, timeout_s=1)
    finished = threading.Event()

    def producer(publish, stop):
        publish("first")
        stop.wait()
        finished.set()

    stream = worker.stream(1, producer)
    assert await anext(stream) == "first"
    await worker.close()
    assert finished.is_set() and not worker.threads
    await stream.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await anext(worker.stream(2, producer))


@pytest.mark.parametrize("provider", ["hf", "pocket", "mlx", "pocket_mlx"])
async def test_closed_adapter_releases_model_even_when_adapter_owner_is_retained(provider):
    from core.config import LLMConfig, TTSConfig
    from core.llm.huggingface import HuggingFaceLLM
    from core.llm.mlx import MLXLLM
    from core.tts.mlx import MLXPocketTTS
    from core.tts.pocket import PocketTTS

    class Model:
        pass

    factories = {
        "hf": lambda: HuggingFaceLLM(LLMConfig(device="cpu")),
        "pocket": lambda: PocketTTS(TTSConfig()),
        "mlx": lambda: MLXLLM(LLMConfig(provider="mlx", device="mlx")),
        "pocket_mlx": lambda: MLXPocketTTS(TTSConfig(provider="pocket_mlx", device="mlx")),
    }
    adapter = factories[provider]()
    adapter.model = Model()
    model_ref = weakref.ref(adapter.model)
    # Keep the adapter alive after close, as a session task/closure can do.
    await adapter.close()
    assert model_ref() is None


async def test_reconnect_uses_a_new_session_with_clean_capture_state(tmp_path):
    for _ in range(2):
        engine = DuplexEngine(config_at(tmp_path))
        try:
            await engine.start()
            await engine.push_audio(np.zeros(480, dtype=np.float32), 0)
            await asyncio.sleep(0.03)
            assert engine.models.asr.received_samples == 480
        finally:
            await asyncio.wait_for(engine.close(), 2)


async def test_worker_cancel_before_start_never_runs_the_producer():
    worker = StreamWorker()
    worker.cancel(4)
    called = []
    result = [item async for item in worker.stream(4, lambda publish, stop: called.append(True))]
    assert not result
    assert not called


async def test_cancel_preserves_a_complete_render_in_flight(tmp_path):
    engine = DuplexEngine(config_at(tmp_path))
    engine.trace = Trace(engine.config)
    packet = Packet(0, 1, 1, np.zeros(480, dtype=np.float32), True)
    engine.state.segments[(0, 1)] = Segment(0, 1, "actually rendered")
    engine.playback.current_packet = packet
    await engine._invalidate("yield")
    assert not engine.state.history
    await engine._reduce("played", packet)
    assert engine.state.history[-1]["content"] == "actually rendered"
    assert engine.state.history[-1]["generation_id"] == 0
    engine.trace.close()


async def test_each_new_response_has_its_own_generation_id(tmp_path):
    engine = DuplexEngine(config_at(tmp_path))
    engine.trace = Trace(engine.config)
    engine._spawn = lambda coroutine, name: coroutine.close()
    await engine._dispatch(Decision(generation="DRAFT"), time.monotonic_ns())
    first = engine.state.gen_id
    await engine._dispatch(Decision(generation="DRAFT"), time.monotonic_ns())
    assert engine.state.gen_id > first
    engine.trace.close()


async def test_event_queue_overload_is_a_logged_fault(tmp_path):
    config = Config.model_validate(
        {
            "runtime": {"queue_size": 1, "queue_timeout_s": 0.01},
            "logging": {"trace_dir": tmp_path},
        }
    )
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    await engine.post("capture", None)
    with pytest.raises(RuntimeError, match="overloaded"):
        await engine.post("capture", None)
    engine.trace.close()
    assert '"kind": "queue_overload"' in (engine.trace.path / "events.jsonl").read_text()
