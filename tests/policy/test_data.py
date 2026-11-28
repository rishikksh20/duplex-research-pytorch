import asyncio
import copy
import json
import time

import numpy as np
import pytest
import soundfile as sf

from core.asr.mock import MockASR
from core.config import Config
from core.policy.checkpoint import Normalizer
from core.policy.observations import ObservationSchema
from script.policy.dataset import (
    PolicyDataset,
    assign_splits,
    check_splits,
    collate,
    validate_episode,
)
from script.policy.preprocess import collect_dialogue
from script.policy.rollout import Scenario, SyntheticEnvironment, demonstration
from script.prepare_policy_data import synthetic_dataset


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    return synthetic_dataset(tmp_path_factory.mktemp("policy-data"), 12)


def test_connected_speaker_family_voice_groups_stay_together():
    records = [
        {
            "episode_id": str(i),
            "conversation_id": str(i),
            "speakers": speakers,
            "source": "synthetic",
            "license": "test",
        }
        for i, speakers in enumerate((["a", "b"], ["b", "c"], ["d"], ["e"], ["f"]))
    ]
    result = assign_splits(copy.deepcopy(records), 42)
    assert result[0]["split"] == result[1]["split"]
    assert result == assign_splits(copy.deepcopy(records), 42)
    result[1]["split"] = "test" if result[0]["split"] != "test" else "train"
    with pytest.raises(ValueError, match="leakage"):
        check_splits(result)
    benchmark = records[0] | {"split": "train", "source": "Full-Duplex-Bench"}
    with pytest.raises(ValueError, match="evaluation-only"):
        check_splits([benchmark])


def test_contiguous_burn_in_padding_and_train_only_normalization(manifest):
    pytest.importorskip("torch")
    train = PolicyDataset(manifest, "train", window=20, burn_in=5)
    assert train[1]["burn_in"] == 5
    np.testing.assert_array_equal(train[0]["x"][-5:], train[1]["x"][:5])
    batch = collate([train[0], train[1]])
    assert not batch["valid"][0, 20:].any()  # Padding.
    assert not batch["valid"][1, :5].any()  # Burn-in.
    assert not batch["head_valid"][1, :5].any()
    raw = PolicyDataset(manifest, "train")
    normalizer = Normalizer.fit(iter(raw))
    assert np.isfinite(normalizer.mean).all() and (normalizer.std > 0).all()
    outlier = raw[0]
    outlier["x"][:] = 1e8
    assert np.abs(normalizer.apply(outlier["x"], outlier["present"])).max() <= 10
    assert normalizer.describe()["fit_split"] == "train"


def test_future_availability_illegal_labels_and_invalid_windows_rejected():
    data = demonstration(Scenario("correction", 1), hold=True)
    schema = ObservationSchema()
    validate_episode(data, schema, "hold")
    broken = copy.deepcopy(data)
    broken["available_ns"][0, broken["present"][0]] = broken["observed_ns"][0] + 1
    with pytest.raises(ValueError, match="Future"):
        validate_episode(broken, schema, "hold")
    broken = copy.deepcopy(data)
    broken["target"][0, 3], broken["head_valid"][0, 3] = 1, True
    with pytest.raises(ValueError, match="not legal"):
        validate_episode(broken, schema, "hold")
    with pytest.raises(ValueError, match="hold path"):
        validate_episode(data, schema, "observed")
    broken = copy.deepcopy(data)
    broken["events"][0]["end_tick"] = 10000
    with pytest.raises(ValueError, match="window"):
        validate_episode(broken, schema, "hold")


def test_checksum_and_split_integrity_are_enforced(tmp_path):
    path = synthetic_dataset(tmp_path, 12)
    manifest = json.loads(path.read_text())
    first = next(e for e in manifest["episodes"] if e["split"] == "train")
    (tmp_path / first["feature_file"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        PolicyDataset(path, "train")


def test_actions_change_future_runtime_observations():
    a, b = (
        SyntheticEnvironment(Scenario("correction", 42)),
        SyntheticEnvironment(Scenario("correction", 42)),
    )
    a.step((0, 0, 0, 0))
    b.step((2, 0, 0, 0))
    assert not np.array_equal(a.observation()["x"], b.observation()["x"])
    assert a.state.capture_sample == b.state.capture_sample
    for _ in range(12):
        a.step((0, 0, 0, 0))
        b.step((0, 0, 0, 0))
    assert a.state.user_text == b.state.user_text  # Matched exogenous script/latency seed.


async def test_two_channel_preprocessing_keeps_arrival_times_and_no_internal_labels(tmp_path):
    audio = np.column_stack((np.full(7680, 0.03), np.full(7680, 0.08))).astype(np.float32)
    source_audio = tmp_path / "private.wav"
    sf.write(source_audio, audio, 24000, subtype="FLOAT")
    source = {
        "episode_id": "human-test",
        "audio": str(source_audio),
        "source": "test",
        "source_kind": "human",
        "license": "generated-test",
        "speakers": ["a", "b"],
        "conversation_id": "test",
        "events": [],
    }

    class DelayedASR(MockASR):
        async def start(self):
            await asyncio.sleep(0.12)

        async def push(self, pcm, sample):
            pushes.append(time.monotonic())
            await super().push(pcm, sample)

    pushes = []
    asr = DelayedASR([{"at_sample": 3840, "text": "Hello"}])
    started = time.monotonic()
    schema, record = await asyncio.wait_for(collect_dialogue(source, Config(), tmp_path, asr), 3)
    assert time.monotonic() - started >= 0.24
    assert asr.received_samples == 7680
    assert pushes[-1] - pushes[0] >= 0.28
    assert record["model_load_seconds"] >= 0.1
    with np.load(tmp_path / record["feature_file"], allow_pickle=False) as data:
        assert not data["head_valid"].any()
        assert (data["target"] == -1).all()
        assert not data["present"][:, schema.names.index("queued_ms")].any()
        assert data["x"][:, schema.names.index("playing")].all()
        assert (data["available_ns"] <= data["observed_ns"][:, None]).all()
    arrivals = [
        json.loads(line) for line in (tmp_path / "human-test.asr.jsonl").read_text().splitlines()
    ]
    assert any(event["text"] == "Hello" for event in arrivals)
