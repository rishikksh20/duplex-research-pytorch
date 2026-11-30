import json

import numpy as np
import pytest

pytest.importorskip("torch")

from core.config import Config  # noqa: E402
from core.duplex import DuplexEngine  # noqa: E402
from core.policy.checkpoint import load_checkpoint  # noqa: E402
from core.policy.interface import PolicyController  # noqa: E402
from core.utils.trace import Trace  # noqa: E402
from script.policy.dataset import PolicyDataset  # noqa: E402
from script.policy.rollout import Scenario  # noqa: E402
from script.policy.trainer import collect_trajectory, run_training  # noqa: E402
from script.prepare_policy_data import synthetic_dataset  # noqa: E402


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("training")
    manifest = synthetic_dataset(root / "data", 12)
    settings = {
        "manifest": str(manifest),
        "output": str(root / "sft"),
        "objective": "sft",
        "epochs": 1,
        "hidden_size": 8,
        "layers": 1,
        "batch_size": 8,
        "seed": 42,
    }
    sft = run_training(settings)
    wl = run_training(
        settings | {"objective": "sft-wl", "initial": str(sft), "output": str(root / "wl")}
    )
    return root, manifest, settings, sft, wl


def test_sft_window_checkpoints_are_portable_and_training_is_repeatable(checkpoints):
    root, manifest, settings, sft, wl = checkpoints
    repeated = run_training(settings | {"output": str(root / "repeat")})
    model, _, _, _ = load_checkpoint(sft)
    other, _, _, _ = load_checkpoint(repeated)
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())
    metadata = json.loads((wl / "policy.json").read_text())
    assert metadata["training"]["objective"] == "sft-wl"
    assert (
        metadata["training"]["split_hash"]
        == PolicyDataset(manifest, "train").manifest["split_hash"]
    )


@pytest.mark.parametrize("objective", ["grpo", "ppo"])
def test_recurrent_rl_repeated_updates_and_frozen_reference_smoke(checkpoints, objective):
    root, _, settings, _, wl = checkpoints
    initial = (wl / "policy.pt").read_bytes()
    checkpoint = run_training(
        settings
        | {
            "objective": objective,
            "initial": str(wl),
            "output": str(root / objective),
            "group_size": 2,
            "update_epochs": 2,
        }
    )
    assert (wl / "policy.pt").read_bytes() == initial
    model, _, normalizer, _ = load_checkpoint(checkpoint)
    trajectory = collect_trajectory(
        model, normalizer, Scenario("correction", 7, duration=20), "cpu"
    )
    assert np.isfinite(trajectory["old_logp"]).all()
    metrics = json.loads((root / objective / "metrics.json").read_text())
    assert np.isfinite(metrics[-1]["train_loss"])
    assert metrics[-1]["environment"] == "synthetic_abstract_runtime"
    train = PolicyDataset(checkpoints[1], "train")
    assert metrics[-1]["source_conversation"] in {r["conversation_id"] for r in train.records}
    assert metrics[-1]["scenario"]["family"] in {r["scenario_family"] for r in train.records}


async def test_shadow_checkpoint_preserves_rules_and_hidden_state_is_session_owned(checkpoints):
    _, _, _, checkpoint, _ = checkpoints
    config = Config.model_validate(
        {"policy": {"type": "gru", "checkpoint": str(checkpoint), "mode": "shadow"}}
    )
    a, b = PolicyController(config), PolicyController(config)
    await a.start()
    await b.start()
    try:
        from core.state import State

        state = State(user_text="What is two plus two", transcript_revision=1, user_active=True)
        assert a.decide(state, 10_000_000_000) == a.rules.decide(state, 10_000_000_000)
        assert a.hidden is not None and b.hidden is None
        assert not a.learned_control
    finally:
        await a.close()
        await b.close()
    assert a.model is None and a.hidden is None


async def test_learned_mode_owns_acoustic_pause_and_stop_stays_external(checkpoints, tmp_path):
    import time

    _, _, _, checkpoint, _ = checkpoints
    config = Config.model_validate(
        {
            "policy": {"type": "gru", "checkpoint": str(checkpoint)},
            "logging": {"trace_dir": tmp_path},
        }
    )
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    await engine.policy.start()
    engine.state.synthesizing = True
    try:
        await engine._reduce("capture", (np.full(480, 0.1, np.float32), 0, time.monotonic_ns()))
        assert not engine.state.paused  # Learned floor head, not an unconditional onset pause.
        import asyncio

        receipt = asyncio.get_running_loop().create_future()
        await engine._reduce("stop", receipt)
        assert engine.state.stopped and receipt.result()
    finally:
        await engine.close()
