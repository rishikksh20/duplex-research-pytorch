import time

import numpy as np
import pytest

from core.config import Config
from core.duplex import DuplexEngine
from core.interfaces import ASREvent
from core.llm.mock import MockLLM
from core.policy.rules import RuleBasedOrchestrator
from core.policy.utterance import context_ready, interpret_utterance
from core.registry import build_specialists
from core.state import State
from core.utils.replay import replay_scenario
from core.utils.trace import Trace


@pytest.mark.parametrize(
    "raw, kind, prompt",
    [
        ("stop thermodynamics explain motion", "switch", "stop thermodynamics. explain motion"),
        (
            "Stop explaining thermodynamics AND explain motion",
            "switch",
            "Stop explaining thermodynamics. explain motion",
        ),
        ("cancel that tell me about motion", "switch", "cancel that. tell me about motion"),
        ("stop thermodynamics explain", "incomplete_switch", "stop thermodynamics. explain"),
        ("Stop.", "cancel", "Stop."),
        ("stop trying to explain motion", "cancel", "stop trying to explain motion"),
        ("stop and don't explain motion", "cancel", "stop and don't explain motion"),
        ("don't stop explaining motion", "request", "don't stop explaining motion"),
        ("explain stopping distance", "request", "explain stopping distance"),
        ("what does stop mean", "request", "what does stop mean"),
        ("stop signs", "request", "stop signs"),
    ],
)
def test_spoken_cancellation_preserves_raw_words_and_negation(raw, kind, prompt):
    result = interpret_utterance(raw)
    assert result.raw == raw and result.kind == kind and result.prompt == prompt


def test_model_context_separates_new_utterance_without_rewriting_history():
    old = "Explain thermodynamics."
    raw = "stop thermodynamics explain motion"
    state = State(user_text=f"{old} {raw}", utterance_start_length=len(old))
    messages = state.messages("Be concise.")
    assert messages[-1]["content"] == f"{old}\n\nstop thermodynamics. explain motion"
    assert state.user_text == f"{old} {raw}"
    state.record_history("user", raw, 1)
    assert state.history[-1]["content"] == raw
    assert "speech transcripts" in messages[0]["content"]


def test_context_window_groups_words_without_starving_continuous_input():
    config = Config()
    now = time.monotonic_ns()
    state = State(
        user_text="Explain motion",
        transcript_revision=1,
        user_active=True,
        last_speech_ns=now,
        last_word_ns=now,
        context_updated_ns=now,
        context_pending_ns=now,
    )
    policy = RuleBasedOrchestrator(config)
    assert policy.decide(state, now + 159_000_000).generation == "IDLE"
    assert policy.decide(state, now + 160_000_000).generation == "DRAFT"
    state.context_updated_ns = now + 120_000_000
    assert policy.decide(state, now + 160_000_000).generation == "IDLE"
    assert policy.decide(state, now + 280_000_000).generation == "DRAFT"
    state.context_updated_ns = now + 630_000_000
    assert context_ready(state, now + 640_000_000, config)
    config.scheduler.context_window_ms = 0
    assert context_ready(state, now, config)


def test_text_buffer_and_interruption_grace_are_independent():
    now = time.monotonic_ns()
    config = Config.model_validate({"scheduler": {"context_window_ms": 1000}})
    state = State(
        user_text="Explain motion",
        transcript_revision=2,
        draft_revision=1,
        queued_samples=480,
        user_active=True,
        last_speech_ns=now,
        last_word_ns=now,
        context_updated_ns=now,
        context_pending_ns=now,
        barge_in_pending=True,
        barge_in_ns=now,
    )
    policy = RuleBasedOrchestrator(config)
    assert policy.decide(state, now + 100_000_000).floor == "HOLD"
    assert state.playing
    assert policy.decide(state, now + 160_000_000).floor == "PAUSE"
    state.user_text = "stop thermodynamics explain motion"
    assert policy.decide(state, now + 1_000_000).floor == "YIELD"


async def test_short_noise_keeps_playback_while_sustained_voice_pauses_from_original_onset(
    tmp_path,
):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    engine.state.synthesizing = True
    now = time.monotonic_ns()
    try:
        await engine._reduce("capture", (np.full(480, 0.1), 0, now))
        assert not engine.state.paused and engine.audio_space.is_set()
        await engine._reduce("capture", (np.zeros(480), 480, now + 40_000_000))
        assert not engine.state.paused
        await engine._reduce("capture", (np.full(480, 0.1), 960, now + 120_000_000))
        await engine._reduce("capture", (np.full(480, 0.1), 1440, now + 160_000_000))
        assert engine.state.paused and not engine.audio_space.is_set()
        assert engine.state.pause_capture_sample == 0
        assert engine.models.asr.received_samples == 1920
    finally:
        await engine.close()


async def test_stop_only_never_calls_llm_and_a_following_request_can_still_run(tmp_path):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    state = engine.state
    state.synthesizing = True
    state.user_active = True
    state.user_text = "Stop."
    state.transcript_revision = 1
    state.revisions = config.scheduler.max_revisions
    now = time.monotonic_ns()
    try:
        await engine._dispatch(engine.policy.decide(state, now), now)
        assert not state.synthesizing and not state.waiting_for_asr
        assert state.user_text == "Stop." and not engine.tasks
        state.user_active = False
        state.last_speech_ns = now - 1_000_000_000
        await engine._dispatch(engine.policy.decide(state, now), now)
        assert not state.user_text and not engine.tasks
        assert state.history[-1]["content"] == "Stop."
        assert state.answered_revision == 1
        assert state.revisions == 0
        await engine._reduce("asr", ASREvent("word", time.monotonic_ns(), "explain motion"))
        state.user_active = True
        later = time.monotonic_ns() + 200_000_000
        assert engine.policy.decide(state, later).generation == "DRAFT"
    finally:
        await engine.close()


async def test_compound_stop_remains_open_until_replacement_arrives(tmp_path):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    engine.state.synthesizing = True
    engine.state.user_active = True
    try:
        await engine._reduce("asr", ASREvent("word", time.monotonic_ns(), "stop thermodynamics"))
        now = time.monotonic_ns()
        await engine._dispatch(engine.policy.decide(engine.state, now), now)
        assert not engine.state.waiting_for_asr and not engine.state.generating
        await engine._reduce("asr", ASREvent("word", time.monotonic_ns(), "explain"))
        assert engine.policy.decide(engine.state, now + 500_000_000).generation == "IDLE"
        await engine._reduce("asr", ASREvent("word", time.monotonic_ns(), "motion"))
        later = time.monotonic_ns() + 200_000_000
        assert engine.policy.decide(engine.state, later).generation == "DRAFT"
        assert engine.state.messages("Be concise.")[-1]["content"] == (
            "stop thermodynamics. explain motion"
        )
        assert engine.state.user_text == "stop thermodynamics explain motion"
    finally:
        await engine.close()


async def test_streamed_topic_switch_answers_motion_without_a_stop_prefix_llm_request(tmp_path):
    class ContextLLM(MockLLM):
        def __init__(self):
            super().__init__()
            self.requests = []

        async def stream(self, messages, gen_id, max_tokens):
            self.requests.append(messages[-1]["content"])
            response = (
                "Motion describes how objects change position over time."
                if "explain motion" in messages[-1]["content"]
                else "Thermodynamics describes how heat and energy move between systems."
            )
            for word in response.split():
                if gen_id in self.cancelled:
                    return
                yield word + " "

    config = Config.model_validate(
        {
            "logging": {"trace_dir": tmp_path},
            "scheduler": {"silence_ms": 160},
            "buffers": {"text_lead_ms": 4000, "draft_tokens": 64},
        }
    )
    scenario = {
        "duration_ms": 4800,
        "speech_spans_ms": [[0, 500], [1300, 2300]],
        "events": [
            {"at_sample": 480 * 24, "text": "Explain thermodynamics"},
            {"at_sample": 1440 * 24, "text": "stop"},
            {"at_sample": 1600 * 24, "text": "thermodynamics"},
            {"at_sample": 1840 * 24, "text": "explain"},
            {"at_sample": 2080 * 24, "text": "motion"},
        ],
    }
    models = build_specialists(config, scenario["events"])
    models.llm = ContextLLM()
    engine = DuplexEngine(config, models)
    try:
        await engine.start()
        await replay_scenario(engine, scenario)
        await engine.finish_input()
        await engine.wait_idle(5)
        assert models.llm.requests == [
            "Explain thermodynamics",
            "Explain thermodynamics\n\nstop thermodynamics. explain motion",
        ]
        assert engine.state.history[-1]["content"].startswith("Motion describes")
        assert any(
            message["content"] == "stop thermodynamics explain motion"
            for message in engine.state.history
        )
        assert models.asr.received_samples == 115200
    finally:
        await engine.close()
