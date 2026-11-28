import time

import numpy as np

from core.acoustic import AcousticEncoder
from core.config import Config
from core.policy.features import FEATURE_NAMES, feature_vector
from core.policy.phrases import phrase_from_draft
from core.policy.rules import RuleBasedOrchestrator, is_acknowledgement
from core.state import State


def test_acoustic_pause_then_semantic_ack_resume_or_correction_yield():
    config = Config()
    policy = RuleBasedOrchestrator(config)
    now = time.monotonic_ns()
    state = State(user_active=True, queued_samples=480, last_speech_ns=now)
    assert policy.decide(state, now).floor == "PAUSE"
    state.paused = True
    state.pause_ns = now
    state.user_active = False
    state.user_text = "hmm"
    assert policy.decide(state, now).floor == "RESUME"
    state.user_text = "wait actually I meant something else"
    state.transcript_revision += 1
    assert policy.decide(state, now).floor == "YIELD"


def test_partial_drafting_and_independent_emission():
    now = time.monotonic_ns()
    state = State(
        user_text="What is two plus two",
        user_active=True,
        transcript_revision=1,
        last_speech_ns=now,
    )
    policy = RuleBasedOrchestrator(Config())
    decision = policy.decide(state, now)
    assert decision.generation == "DRAFT"
    assert decision.emission == "WAIT"
    state.draft_revision = 1
    state.draft = "Four. "
    assert policy.decide(state, now).emission == "WAIT"
    state.user_active = False
    assert policy.decide(state, now + 800_000_000).emission == "EMIT"


def test_instruction_and_stale_semantic_vad_do_not_cut_short_wait():
    now = time.monotonic_ns()
    state = State(
        user_text="Let me finish explaining",
        draft="Okay. ",
        draft_revision=1,
        transcript_revision=1,
        last_speech_ns=now - 500_000_000,
        semantic_vad=(0.9,) * 4,
        semantic_vad_ns=now - 1_000_000_000,
    )
    assert RuleBasedOrchestrator(Config()).decide(state, now).emission == "WAIT"


def test_phrase_boundaries_and_availability_flags():
    assert phrase_from_draft("Four. More", False, Config()) == ("Four.", "More")
    assert phrase_from_draft("incomple", False, Config()) == ("", "incomple")
    assert phrase_from_draft("Two words\n", False, Config()) == ("Two words", "")
    state = State(last_speech_ns=time.monotonic_ns())
    values = feature_vector(state, time.monotonic_ns(), 24000)
    assert len(values) == len(FEATURE_NAMES)
    assert values[FEATURE_NAMES.index("semantic_vad_valid")] == 0
    assert is_acknowledgement("mm-hmm")
    assert not is_acknowledgement("yes but stop")


def test_stereo_acoustic_channel_layout():
    encoder = AcousticEncoder(Config().models.acoustic)
    for _ in range(4):
        encoder.push(np.ones(480, dtype=np.float32) * 0.1, np.zeros(480, dtype=np.float32))
    snapshot = encoder.snapshot()
    assert snapshot.shape == (1, 2, 40000)
    assert np.any(snapshot[0, 0])
    assert not np.any(snapshot[0, 1])
