import asyncio
import copy
import json
import time

import pytest

from core.config import Config
from core.duplex import DuplexEngine
from core.interfaces import ASREvent
from core.llm.mock import MockLLM
from core.policy.rules import RuleBasedOrchestrator
from core.policy.text import SpeechTextFilter
from core.registry import build_specialists
from core.state import State
from core.tts.mock import MockTTS
from core.utils.replay import replay_scenario
from core.utils.trace import Trace


@pytest.mark.parametrize(
    "chunks",
    [
        ["[interrupted] [interrupted] London."],
        ["[inter", "rupted] [", "INTERRUPTED", "] London."],
        list("[ interrupted ] London."),
        ["[", " " * 1000, "interrupted", "] London."],
    ],
)
def test_runtime_markers_are_not_speakable_even_across_chunks(chunks):
    cleaner = SpeechTextFilter()
    result = "".join(cleaner.push(chunk) for chunk in chunks) + cleaner.push("", final=True)
    assert result.strip() == "London."
    assert len(cleaner.pending) <= 64


def test_speech_filter_preserves_regular_brackets_and_drops_unfinished_control_tokens():
    cleaner = SpeechTextFilter()
    assert cleaner.push("A [0, 1] interval. ") == "A [0, 1] interval. "
    assert cleaner.push("[interrup") == ""
    assert cleaner.push("", final=True) == ""


def test_internal_history_metadata_and_legacy_markers_never_enter_llm_dialogue():
    state = State(interrupted_reply=True, user_text="Sorry, I mean England.")
    state.record_history("user", "What is the capital of India?", 1)
    state.record_history("assistant", "", 1, segment_id=1, interrupted=True, played_samples=480)
    state.history.append({"role": "assistant", "content": "[interrupted]"})
    messages = state.messages("Answer briefly.")
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"].endswith("Sorry, I mean England.")
    assert "India" in str(messages)
    assert "[interrupted]" not in str(messages)
    assert "updated request" in messages[0]["content"]


def test_late_played_receipt_stays_before_the_newer_user_turn():
    state = State()
    state.record_history("user", "What is the capital of India?", 1)
    state.record_history("assistant", "", 1, segment_id=1, interrupted=True, played_samples=480)
    state.record_history("user", "Sorry, I mean England.", 3)
    state.record_history("assistant", "The capital of India is New Delhi.", 1, segment_id=1)
    messages = state.messages("Answer briefly.")
    assert messages[-1] == {"role": "user", "content": "Sorry, I mean England."}
    assert messages[-2]["content"] == "The capital of India is New Delhi."
    assert not any(message.get("interrupted") for message in state.history)
    for generation in range(4, 100):
        state.record_history("user", str(generation), generation)
    assert len(state.history) == 64 and state.history[-1]["content"] == "99"


def paused_engine(tmp_path):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    state = engine.state
    state.user_text = "What is the capital of India?"
    state.recorded_user_length = state.draft_text_length = len(state.user_text)
    state.record_history("user", state.user_text, 0)
    state.draft_revision = state.transcript_revision = 1
    state.synthesizing = True
    engine._pause(time.monotonic_ns(), 24000)
    return engine


async def test_acoustic_timeout_waits_for_asr_without_replaying_the_old_question(tmp_path):
    engine = paused_engine(tmp_path)
    try:
        now = engine.state.pause_ns + 900_000_000
        decision = engine.policy.decide(engine.state, now)
        assert decision.floor == "YIELD" and decision.generation == "IDLE"
        await engine._dispatch(decision, now)
        assert engine.state.waiting_for_asr
        assert engine.policy.decide(engine.state, now + 900_000_000).generation == "IDLE"
        assert not any(task.get_name().startswith("llm-") for task in engine.tasks)
        await engine._reduce(
            "asr",
            ASREvent(
                "word",
                time.monotonic_ns(),
                "Sorry, I mean England.",
                metadata={"audio_end_sample": 48000},
            ),
        )
        assert not engine.state.waiting_for_asr
        assert engine.policy.decide(engine.state, now + 1_000_000_000).generation == "DRAFT"
        assert engine.state.messages("Answer briefly.")[-1]["content"].endswith("England.")
    finally:
        engine.trace.close()


async def test_late_previous_audio_does_not_satisfy_new_input_wait(tmp_path):
    engine = paused_engine(tmp_path)
    try:
        now = engine.state.pause_ns + 900_000_000
        await engine._dispatch(engine.policy.decide(engine.state, now), now)
        await engine._reduce(
            "asr",
            ASREvent("word", time.monotonic_ns(), "please", metadata={"audio_end_sample": 20000}),
        )
        assert "please" in engine.state.user_text  # Retain recognized captured audio.
        assert engine.state.waiting_for_asr
        assert engine.policy.decide(engine.state, now + 1_000_000_000).generation == "IDLE"
    finally:
        engine.trace.close()


def test_correction_cancels_playback_without_waiting_for_old_tts_to_finish():
    state = State(
        user_text="India Sorry, I mean England.",
        recorded_user_length=5,
        transcript_revision=2,
        draft_revision=1,
        synthesizing=True,
        queued_samples=480,
    )
    decision = RuleBasedOrchestrator(Config()).decide(state, time.monotonic_ns())
    assert decision.floor == "YIELD" and decision.generation == "REVISE"


async def test_barge_in_before_first_pcm_pauses_pending_synthesis(tmp_path):
    import numpy as np

    config = Config.model_validate(
        {"logging": {"trace_dir": tmp_path}, "scheduler": {"barge_in_grace_ms": 0}}
    )
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    engine.state.synthesizing = True
    try:
        await engine._reduce(
            "capture", (np.full(480, 0.1, dtype=np.float32), 0, time.monotonic_ns())
        )
        assert engine.state.paused
        assert not engine.audio_space.is_set()
    finally:
        engine.trace.close()


async def test_india_to_england_with_delayed_asr_never_restarts_india_or_speaks_markers(tmp_path):
    class ContextLLM(MockLLM):
        def __init__(self):
            super().__init__()
            self.requests = []

        async def stream(self, messages, gen_id, max_tokens):
            self.requests.append((time.monotonic_ns(), copy.deepcopy(messages)))
            response = (
                "Okay, the capital of England is London."
                if "England" in messages[-1]["content"]
                else "The capital of India is New Delhi."
            )
            for chunk in [
                "[inter",
                "rupted] [interrupted] ",
                *[word + " " for word in response.split()],
            ]:
                await asyncio.sleep(0.002)
                if gen_id in self.cancelled:
                    return
                yield chunk

    class RecordingTTS(MockTTS):
        def __init__(self):
            super().__init__()
            self.phrases = []

        async def stream(self, phrase, gen_id):
            self.phrases.append(phrase)
            async for chunk in super().stream(phrase, gen_id):
                yield chunk

    config = Config.model_validate(
        {
            "logging": {"trace_dir": tmp_path},
            "scheduler": {"silence_ms": 160, "takeover_ms": 240},
            "buffers": {"text_lead_ms": 4000, "draft_tokens": 64},
        }
    )
    scenario = {
        "duration_ms": 4200,
        "speech_spans_ms": [[0, 320], [800, 1300]],
        "events": [
            {"at_sample": 9600, "text": "What is the capital of India?", "end_sample": 7680},
            {"at_sample": 43200, "text": "Sorry, I mean England.", "end_sample": 31200},
        ],
    }
    models = build_specialists(config, scenario["events"])
    models.llm, models.tts = ContextLLM(), RecordingTTS()
    engine = DuplexEngine(config, models)
    try:
        await engine.start()
        await replay_scenario(engine, scenario)
        await engine.finish_input()
        await engine.wait_idle(5)
        assert len(models.llm.requests) == 2
        assert models.llm.requests[1][1][-1]["content"].endswith("Sorry, I mean England.")
        assert all("[interrupted]" not in str(messages) for _, messages in models.llm.requests)
        assert models.tts.phrases == [
            "The capital of India is New Delhi.",
            "Okay, the capital of England is London.",
        ]
        assert engine.state.history[-1]["content"] == "Okay, the capital of England is London."
        assert any(message.get("interrupted") for message in engine.state.history)
        assert models.asr.received_samples == 100800
    finally:
        await engine.close()
    events = [
        json.loads(line) for line in (engine.trace.path / "events.jsonl").read_text().splitlines()
    ]
    correction_ns = next(
        e["observed_ns"]
        for e in events
        if e["kind"] == "asr" and "England" in e["event"].get("text", "")
    )
    assert models.llm.requests[1][0] >= correction_ns
    assert not [e for e in events if e["kind"] in {"fault", "shutdown_fault"}]
