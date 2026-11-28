import itertools
import json
import time
from dataclasses import replace

import numpy as np
import pytest

from core.config import Config
from core.duplex import DuplexEngine
from core.policy.actions import Decision
from core.policy.checkpoint import Normalizer, load_checkpoint, save_checkpoint
from core.policy.interface import PolicyController
from core.policy.masks import CONTEXT_NAMES, ActionContext, action_masks, head_mask, legal_action
from core.policy.observations import ObservationSchema, observe, text_key
from core.state import State
from core.utils.trace import Trace


def test_every_boolean_context_has_a_legal_noop_on_every_head():
    for row in itertools.product((False, True), repeat=len(CONTEXT_NAMES)):
        context = ActionContext(*row)
        assert legal_action(context, (0, 0, 0, 0))
    with pytest.raises(ValueError):
        Decision.from_indices((0, 0, 8, 0))


def test_conditional_effects_and_pre_pcm_pause_are_shared():
    context = ActionContext(
        response=True,
        synthesizing=True,
        newer=True,
        pending=True,
        valid_generation=False,
        phrase=True,
    )
    assert head_mask(context, ())[1]  # A synthesis request can be stopped before its first PCM.
    assert head_mask(context, (2,))[2]  # Yield can request a fresh revision.
    assert not head_mask(context, (2, 2))[1]  # Old phrase cannot survive yield/revise.
    context = ActionContext(response=True, phrase=True, valid_generation=True)
    assert head_mask(context, (0, 0))[1]
    assert not head_mask(context, (0, 0, 1))[1]  # EMIT and ACK cannot both synthesize.
    assert not head_mask(replace(context, asr_ready=False), (0, 0))[1]
    assert head_mask(ActionContext(user_active=True, ack_ready=True, response=True), (0, 0, 0))[1]


def test_schema_missingness_and_future_semantics_are_explicit():
    now, config = time.monotonic_ns(), Config()
    state = State(user_text="Please don't interrupt", gen_id=2, last_speech_ns=now)
    schema = ObservationSchema(2, "test@revision:mean-prefix-l2-v1")
    plain = observe(state, now, config, schema)
    assert len(plain["x"]) == len(schema.names)
    index = schema.names.index("semantic_vad_0")
    assert not plain["present"][index] and plain["x"][index] == 0
    item = {
        "key": text_key(state.user_text),
        "vector": [0.1, 0.2],
        "observed_ns": now - 1,
        "generation_id": 2,
    }
    available = observe(state, now, config, schema, {"user": item})
    assert available["present"][schema.names.index("user_semantic_0")]
    stale = observe(state, now, config, schema, {"user": item | {"generation_id": 1}})
    assert not stale["present"][schema.names.index("user_semantic_0")]
    with pytest.raises(ValueError, match="Future semantic"):
        observe(state, now, config, schema, {"user": item | {"observed_ns": now + 1}})
    state.last_word_ns = now + 1
    with pytest.raises(ValueError, match="Future signal"):
        observe(state, now, config)


def test_checkpoint_roundtrip_and_schema_vocabulary_rejection(tmp_path):
    pytest.importorskip("torch")
    from core.policy.model import DuplexPolicy

    schema = ObservationSchema()
    normalizer = Normalizer(np.zeros(len(schema.names)), np.ones(len(schema.names)))
    model = DuplexPolicy(len(schema.names), hidden_size=8, layers=1)
    save_checkpoint(tmp_path, model, schema, normalizer, seed=42)
    loaded, _, _, _ = load_checkpoint(tmp_path, schema)
    assert all(not p.requires_grad for p in loaded.parameters())
    metadata = json.loads((tmp_path / "policy.json").read_text())
    (tmp_path / "policy.json").write_text(json.dumps(metadata | {"schema_hash": "old"}))
    with pytest.raises(ValueError, match="feature schema"):
        load_checkpoint(tmp_path, schema)
    metadata["vocabulary"][0].reverse()
    (tmp_path / "policy.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="vocabulary"):
        load_checkpoint(tmp_path, schema)


async def test_recording_uses_exact_live_observation_and_preserves_rules(tmp_path):
    config = Config.model_validate({"policy": {"record": True}, "logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    engine.state.user_text = "Hello"
    engine.state.transcript_revision = 1
    engine.state.user_active = True
    engine.state.last_speech_ns = time.monotonic_ns()
    try:
        await engine._reduce("tick", time.monotonic_ns())
        assert isinstance(engine.policy, PolicyController)
        record = engine.policy.last_record
        replay = observe(
            State(
                user_text="Hello",
                transcript_revision=1,
                user_active=True,
                last_speech_ns=engine.state.last_speech_ns,
            ),
            record["observed_ns"],
            config,
        )
        np.testing.assert_array_equal(record["x"], replay["x"])
        np.testing.assert_array_equal(record["context"], replay["context"])
        assert record["action"][1] == 1
    finally:
        await engine.close()
    row = json.loads((engine.trace.path / "policy-records.jsonl").read_text().splitlines()[0])
    assert row["observed_ns"] == record["observed_ns"]
    assert (engine.trace.path / "feature-schema.json").is_file()  # Existing telemetry is separate.


async def test_policy_semantics_rejects_old_generation_and_changed_text(tmp_path):
    config = Config.model_validate({"policy": {"record": True}, "logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.state.user_text = "new question"
    engine.state.gen_id = 3
    for generation, text in ((2, "new question"), (3, "old question")):
        await engine._reduce(
            "policy_semantic",
            {
                "generation_id": generation,
                "channel": "user",
                "key": text_key(text),
                "vector": [],
                "observed_ns": time.monotonic_ns(),
            },
        )
    assert not engine.state.policy_semantics
    await engine.policy.close()


def test_masks_are_identical_for_runtime_and_replayed_contexts():
    for context in (
        ActionContext(),
        ActionContext(response=True, newer=True, pending=True),
        ActionContext(paused=True, response=True, valid_generation=True),
    ):
        copy = ActionContext.from_array(context.array())
        for action in itertools.product(range(4), range(3), range(2), range(2)):
            assert action_masks(copy, action) == action_masks(context, action)


async def test_semantic_worker_is_frozen_bounded_and_joins_before_release():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    config = Config.model_validate(
        {
            "policy": {
                "semantic_dim": 2,
                "semantic_checkpoint": "/tmp/test-encoder",
                "semantic_model_id": "test/encoder",
                "semantic_revision": "b" * 40,
            }
        }
    )
    controller = PolicyController(config)
    calls = []

    def load():
        controller.tokenizer = lambda *args, **kwargs: {
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "attention_mask": torch.ones(1, 4),
        }

        def encoder(**kwargs):
            assert torch.is_inference_mode_enabled() and not kwargs["use_cache"]
            calls.append(True)
            return SimpleNamespace(last_hidden_state=torch.ones(1, 4, 4))

        controller.encoder = encoder

    controller._load_encoder = load
    await controller.start()
    try:
        first = await controller.encode("user", "hello", 1)
        second = await controller.encode("user", "hello", 2)
        assert len(calls) == 1 and second["generation_id"] == 2
        np.testing.assert_array_equal(first["vector"], second["vector"])
        for i in range(65):
            await controller.encode("user", str(i), 2)
        assert len(controller.cache) == 64
    finally:
        await controller.close()
    assert not controller.encoder_worker.threads and controller.encoder is None
