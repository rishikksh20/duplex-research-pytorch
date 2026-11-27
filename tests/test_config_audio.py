import json

import numpy as np
import pytest
from pydantic import ValidationError

from core.config import Config, load_config
from core.utils.assets import sha256, verify_manifest
from core.utils.audio import Framer, Resampler


def test_strict_nested_overlays_and_cli(tmp_path):
    base = tmp_path / "base.yaml"
    overlay = tmp_path / "overlay.yaml"
    base.write_text("runtime: {policy_ms: 80}\nmodels: {llm: {device: cpu}}\n")
    overlay.write_text("runtime: {policy_ms: 40}\n")
    config = load_config([base, overlay], ["buffers.draft_tokens=16"])
    assert config.runtime.policy_ms == 40
    assert config.models.llm.device == "cpu"
    assert config.buffers.draft_tokens == 16
    with pytest.raises(ValidationError):
        load_config([base], ["models.llm.typo=true"])


@pytest.mark.parametrize(
    "values",
    [
        {"runtime": {"policy_ms": 30}},
        {"buffers": {"audio_target_ms": 240, "audio_max_ms": 120}},
        {"models": {"asr": {"flush": {"enabled": True}}}},
        {"models": {"asr": {"fallback": "silent_switch"}}},
        {"language": "fr", "models": {"tts": {"provider": "pocket"}}},
    ],
)
def test_invalid_profiles_fail(values):
    with pytest.raises(ValidationError):
        Config.model_validate(values)


def test_document_example_schema_is_supported():
    assert load_config(["docs/local-kyutai.example.yaml"]).models.asr.provider == "kyutai_rust"


def test_framing_preserves_every_sample():
    framer = Framer(1920)
    source = np.arange(2401, dtype=np.float32)
    frames = []
    for chunk in np.array_split(source, 7):
        frames.extend(framer.push(chunk))
    tail, padding = framer.finish()
    frames.append(tail)
    output = np.concatenate(frames)
    np.testing.assert_array_equal(output[: len(source)], source)
    assert padding == 1439
    assert np.count_nonzero(output[len(source) :]) == 0


def test_persistent_resampling_matches_one_stream():
    source = np.sin(np.arange(48000, dtype=np.float32) * 0.03)
    stream = Resampler(48000, 24000)
    pieces = [stream.push(part) for part in np.array_split(source, 137)]
    pieces.append(stream.push(np.empty(0, dtype=np.float32), last=True))
    reference = Resampler(48000, 24000).push(source, last=True)
    np.testing.assert_allclose(np.concatenate(pieces), reference, atol=1e-6)
    assert stream.input_samples == 48000
    assert stream.output_samples == 24000


def test_manifest_tamper_detection(tmp_path):
    asset = tmp_path / "weights"
    asset.write_text("original")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "models": {},
                "files": [{"path": str(asset), "sha256": sha256(asset)}],
            }
        )
    )
    config = Config.model_validate({"assets": {"manifest": manifest}})
    verify_manifest(config)
    asset.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_manifest(config)
