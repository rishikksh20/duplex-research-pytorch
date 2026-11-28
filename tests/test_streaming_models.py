import time
from types import SimpleNamespace

import numpy as np
import pytest

from core.asr.nemotron import DecodedWords, MelChunks
from core.config import Config, LLMConfig
from core.duplex import DuplexEngine
from core.interfaces import ASREvent
from core.policy.rules import RuleBasedOrchestrator
from core.state import State
from core.utils.trace import Trace
from ui.models import ModelSelection, prepare_selection, validate_selection


@pytest.mark.parametrize("lookahead", [0, 1, 6, 13])
def test_streaming_frontend_matches_whole_audio_including_first_80ms_boundary(lookahead):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import NemotronAsrStreamingFeatureExtractor

    extractor = NemotronAsrStreamingFeatureExtractor()

    class Processor:
        feature_extractor = extractor
        num_mel_frames_first_audio_chunk = 1 + 8 * lookahead
        num_mel_frames_per_audio_chunk = 8 * (1 + lookahead)

        def __call__(self, raw, **kwargs):
            assert not kwargs["is_first_audio_chunk"]
            return extractor(raw, sampling_rate=16000, center=False, return_tensors="pt")

    audio = np.random.default_rng(42).normal(0, 0.03, 16000 * 3).astype(np.float32)
    whole = extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
    chunks = MelChunks(Processor())
    streamed = []
    for start in range(0, len(audio), 320):
        chunks.append(audio[start : start + 320])
        while (features := chunks.pop()) is not None:
            streamed.append(features)
        assert len(chunks.buffer) < chunks.required_samples
    streamed = torch.cat(streamed, dim=1)
    torch.testing.assert_close(streamed, whole[:, : streamed.shape[1]], atol=2e-5, rtol=1e-5)
    assert streamed.shape[1] == chunks.frames


def test_decoded_words_hold_subwords_without_fabricating_alignment():
    events = []
    words = DecodedWords(events.append)
    for piece in ("cap", "ital", " of", " India"):
        words.feed(piece, {"audio_end_sample": 4800})
    assert [e.text for e in events] == ["capital", "of"]
    words.flush()
    assert [e.text for e in events] == ["capital", "of", "India"]
    assert all(
        e.start_sample is None and e.end_sample is None and not e.probabilities for e in events
    )
    with pytest.raises(RuntimeError, match="budget"):
        words.feed("x" * 257, {})


def test_silence_cannot_commit_a_prefix_until_asr_progress_and_final_word_are_ready():
    config = Config.model_validate(
        {
            "models": {
                "asr": {
                    "provider": "nemotron",
                    "silence_ms": 240,
                    "semantic_vad": {"enabled": False},
                }
            }
        }
    )
    now = time.monotonic_ns()
    state = State(
        user_text="What is the capital of",
        draft="Incomplete answer. ",
        draft_revision=1,
        transcript_revision=1,
        capture_sample=48000,
        last_speech_sample=24000,
        last_speech_ns=now - 1_000_000_000,
    )
    policy = RuleBasedOrchestrator(config)
    assert policy.decide(state, now).emission == "WAIT"
    state.asr_processed_sample = 24000 + 240 * 24
    state.asr_pending_word = True
    assert policy.decide(state, now).emission == "WAIT"
    state.asr_pending_word = False
    assert policy.decide(state, now).emission == "EMIT"
    # New final content must revise the speculative prefix before it can speak.
    state.user_text += " India"
    state.transcript_revision += 1
    assert policy.decide(state, now).generation == "REVISE"


async def test_late_punctuation_updates_its_user_turn_without_a_new_reply(tmp_path):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    engine = DuplexEngine(config)
    engine.trace = Trace(config)
    state = engine.state
    state.user_text = "What is the capital of India"
    state.recorded_user_length = len(state.user_text)
    state.record_history("user", state.user_text, 1)
    state.transcript_revision = state.draft_revision = state.answered_revision = 1
    try:
        await engine._reduce(
            "asr", ASREvent("word", time.monotonic_ns(), "?", metadata={"punctuation_only": True})
        )
        assert state.user_text.endswith("India?")
        assert state.history[-1]["content"].endswith("India?")
        assert not state.pending_user_text
        assert state.transcript_revision == 1
        assert engine.policy.decide(state, time.monotonic_ns()).generation == "IDLE"
        state.capture_sample = 48000
        await engine._reduce(
            "asr",
            ASREvent(
                "progress",
                time.monotonic_ns(),
                metadata={"audio_end_sample": 24000, "pending_word": True},
            ),
        )
        assert state.asr_processed_sample == 24000 and state.asr_pending_word
        for invalid in (23999, 48001):
            with pytest.raises(ValueError, match="ASR progress"):
                await engine._reduce(
                    "asr",
                    ASREvent(
                        "progress",
                        time.monotonic_ns(),
                        metadata={"audio_end_sample": invalid, "pending_word": False},
                    ),
                )
    finally:
        engine.trace.close()


def test_new_models_pin_revisions_reuse_cpu_cuda_files_and_reject_mlx(tmp_path, monkeypatch):
    selected = ModelSelection.model_validate(
        {
            "asr": {"model": "nemotron-0.6b", "device": "cpu"},
            "llm": {"model": "lfm3-1.7b", "device": "cpu"},
            "tts": {"model": "pocket", "device": "cpu"},
        }
    )
    unsupported = selected.model_copy(deep=True)
    unsupported.asr.device = "mlx"
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="no verified MLX"):
        validate_selection(unsupported)
    calls = []

    def snapshot(repo, revision=None):
        calls.append((repo, revision))
        assert len(revision) == 40
        return {"path": str(tmp_path / repo), "revision": revision}

    monkeypatch.setattr("ui.models.snapshot", snapshot)
    monkeypatch.setattr("ui.models.validate_selection", lambda selected: None)
    monkeypatch.setattr(
        "ui.models.prepare_public_pocket", lambda: {"config_path": "p", "voice": "a"}
    )
    cpu = prepare_selection(Config(), selected, lambda message: None)
    selected.asr.device = selected.llm.device = "cuda"
    cuda = prepare_selection(Config(), selected, lambda message: None)
    assert cpu.models.asr.provider == cuda.models.asr.provider == "nemotron"
    assert cpu.models.asr.checkpoint_path == cuda.models.asr.checkpoint_path
    assert cpu.models.llm.checkpoint_path == cuda.models.llm.checkpoint_path
    assert calls[:2] == calls[2:]
    assert cuda.models.asr.streaming_chunk_ms == 80
    assert not cuda.models.asr.semantic_vad.enabled
    assert not cuda.models.llm.enable_thinking and not cuda.models.llm.trust_remote_code
    assert cuda.models.llm.repetition_penalty == 1.1


@pytest.mark.parametrize("thinking", [False, True])
async def test_lfm3_streams_only_visible_answer_and_resets_reasoning_state(thinking):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from core.llm.huggingface import HuggingFaceLLM

    vocabulary = {"[UNK]": 0, "<think>": 1, "</think>": 2, "private": 3, "London": 4, ".": 5}
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[UNK]",
        additional_special_tokens=["<think>", "</think>"],
    )

    def template(*args, **kwargs):
        assert kwargs["enable_thinking"] == thinking
        return transformers.BatchEncoding({"input_ids": torch.tensor([[0]])})

    tokenizer.apply_chat_template = template

    class Model:
        config = SimpleNamespace(model_type="lfm3")
        device = "cpu"

        def generate(self, **kwargs):
            assert kwargs["repetition_penalty"] == 1.1
            assert "past_key_values" not in kwargs
            stream = kwargs["streamer"]
            stream.put(torch.tensor([[0]]))  # Prompt must not reach speech.
            for token in (3, 2, 4, 5) if thinking else (1, 3, 2, 4, 5):
                stream.put(torch.tensor([token]))
            stream.end()

    adapter = HuggingFaceLLM(
        LLMConfig(device="cpu", repetition_penalty=1.1, enable_thinking=thinking)
    )
    adapter.model, adapter.tokenizer = Model(), tokenizer
    try:
        for gen in (1, 2):
            output = "".join([text async for text in adapter.stream([], gen, 32)])
            assert output.strip() == "London ."
            assert "private" not in output
    finally:
        await adapter.close()
