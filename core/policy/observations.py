"""Versioned causal policy observations, separate from Stage 1 telemetry."""

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

from core.policy.actions import HEAD_NAMES, VOCABULARY
from core.policy.features import FEATURE_NAMES, feature_vector
from core.policy.masks import CONTEXT_NAMES, action_context

EXTRA_NAMES = (
    "synthesizing",
    "generation_done",
    "render_pending_ms",
    "waiting_for_asr",
    "asr_pending_word",
    "asr_progress_lag_ms",
    "asr_progress_age_ms",
    "fast_age_ms",
    "pending_words",
    "newer_context",
    "phrase_ready",
    "revision_count",
    "draft_age_ms",
    "ack_age_ms",
    "speech_duration_ms",
    "do_not_interrupt",
    "user_semantic_age_ms",
    "draft_semantic_age_ms",
    "played_semantic_age_ms",
    *(
        f"last_{head}_{value.lower()}"
        for head, choices in zip(HEAD_NAMES, VOCABULARY, strict=False)
        for value in choices
    ),
)
CHANNELS = ("user", "draft", "played")


@dataclass(frozen=True)
class ObservationSchema:
    semantic_dim: int = 0
    encoder_revision: str = "none"

    def __post_init__(self):
        if not 0 <= self.semantic_dim <= 512:
            raise ValueError("Invalid semantic dimension")
        if self.semantic_dim and self.encoder_revision == "none":
            raise ValueError("Semantic features require a pinned encoder identity")

    @property
    def names(self):
        return (
            *FEATURE_NAMES,
            *EXTRA_NAMES,
            *(f"{channel}_semantic_{i}" for channel in CHANNELS for i in range(self.semantic_dim)),
        )

    def describe(self):
        return {
            "family": "duplex-policy",
            "version": 2,
            "names": list(self.names),
            "semantic_dim": self.semantic_dim,
            "encoder_revision": self.encoder_revision,
            "missing": "zero_with_false_present",
            "time_unit": "milliseconds",
            "context_version": 1,
            "context_names": list(CONTEXT_NAMES),
            "frame_ms": 80,
            "capture_hz": 24000,
            "input_layout": "normalized_values_concat_present",
        }

    @property
    def hash(self):
        return hashlib.sha256(json.dumps(self.describe(), sort_keys=True).encode()).hexdigest()


def semantic_texts(state):
    played = next(
        (
            m["content"]
            for m in reversed(state.history)
            if m["role"] == "assistant" and not m.get("interrupted")
        ),
        "",
    )
    return {"user": state.user_text[-2048:], "draft": state.draft[-2048:], "played": played[-2048:]}


def text_key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def observe(state, now_ns, config, schema=ObservationSchema(), semantics=None):
    timestamps = (
        state.last_word_ns,
        state.semantic_vad_ns,
        state.vap_ns,
        state.last_speech_ns,
        state.last_draft_ns,
        state.last_ack_ns,
        state.asr_progress_ns,
        state.fast_features_ns,
    )
    if any(stamp > now_ns for stamp in timestamps):
        raise ValueError("Future signal cannot enter policy observations")
    context = action_context(state, now_ns, config)
    values = list(feature_vector(state, now_ns, config.audio.wire_hz))
    present = [True] * len(values)
    available = [now_ns] * len(values)
    for i in range(4):
        present[i] = FEATURE_NAMES[i] in state.fast_features
        available[i] = state.fast_features_ns
    for i in range(12, 18):
        present[i] = len(state.semantic_vad) == 4
        available[i] = state.semantic_vad_ns
    present[18] = state.last_word_ns > 0
    available[18] = state.last_word_ns
    for i in range(19, 25):
        present[i] = bool(state.vap_features)
        available[i] = state.vap_ns
    extra = [
        float(state.synthesizing),
        float(state.generation_done),
        state.render_pending_samples / 24,
        float(state.waiting_for_asr),
        float(state.asr_pending_word),
        max(0, state.capture_sample - state.asr_processed_sample) / 24,
        (now_ns - state.asr_progress_ns) / 1e6 if state.asr_progress_ns else 0,
        (now_ns - state.fast_features_ns) / 1e6 if state.fast_features_ns else 0,
        len(state.pending_user_text.split()),
        float(context.newer),
        float(context.phrase),
        state.revisions,
        (now_ns - state.last_draft_ns) / 1e6 if state.last_draft_ns else 0,
        (now_ns - state.last_ack_ns) / 1e6 if state.last_ack_ns else 0,
        (now_ns - state.speech_start_ns) / 1e6 if state.user_active else 0,
        float(
            bool(re.search(r"(?:do not|don't) interrupt|let me finish", state.user_text.lower()))
        ),
        0,
        0,
        0,
    ]
    last = getattr(state, "last_policy_action", (0, 0, 0, 0))
    extra += [
        float(last[h] == i) for h, choices in enumerate(VOCABULARY) for i in range(len(choices))
    ]
    values.extend(extra)
    present.extend([True] * len(extra))
    available.extend([now_ns] * len(extra))
    for name in (
        "draft_age_ms",
        "ack_age_ms",
        "asr_progress_lag_ms",
        "asr_progress_age_ms",
        "asr_pending_word",
        "fast_age_ms",
    ):
        index = schema.names.index(name)
        present[index] = (
            bool(state.last_draft_ns)
            if name == "draft_age_ms"
            else bool(state.last_ack_ns)
            if name == "ack_age_ms"
            else bool(state.fast_features_ns)
            if name == "fast_age_ms"
            else config.models.asr.provider == "nemotron" and bool(state.asr_progress_ns)
        )
        if name.startswith("asr_"):
            available[index] = state.asr_progress_ns
    for channel, text in semantic_texts(state).items():
        item = (semantics or {}).get(channel)
        valid = bool(
            item
            and text
            and item["key"] == text_key(text)
            and item["generation_id"] == state.gen_id
        )
        if valid and item["observed_ns"] > now_ns:
            raise ValueError("Future semantic embedding")
        age_index = schema.names.index(f"{channel}_semantic_age_ms")
        present[age_index] = valid
        if valid:
            values[age_index] = (now_ns - item["observed_ns"]) / 1e6
            available[age_index] = item["observed_ns"]
        vector = np.asarray(item["vector"] if valid else np.zeros(schema.semantic_dim), np.float32)
        if vector.shape != (schema.semantic_dim,):
            raise ValueError("Semantic feature shape mismatch")
        values.extend(vector.tolist())
        present.extend([valid] * schema.semantic_dim)
        available.extend([item["observed_ns"] if valid else 0] * schema.semantic_dim)
    x = np.asarray(values, dtype=np.float32)
    valid = np.asarray(present, dtype=np.bool_)
    x[~valid] = 0
    if x.shape != (len(schema.names),) or not np.isfinite(x).all():
        raise ValueError("Invalid policy observation")
    return {
        "x": x,
        "present": valid,
        "available_ns": np.asarray(available, np.int64),
        "observed_ns": now_ns,
        "capture_sample": state.capture_sample,
        "context": context.array(),
    }
