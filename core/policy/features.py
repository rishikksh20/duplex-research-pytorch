"""Named causal observations for deterministic and future learned controllers."""

import hashlib
import json

import numpy as np

FEATURE_NAMES = (
    "user_rms",
    "played_rms",
    "user_active",
    "overlap",
    "silence_ms",
    "playing",
    "paused",
    "draft_words",
    "queued_ms",
    "generating",
    "context_version",
    "transcript_words",
    "semantic_vad_0",
    "semantic_vad_1",
    "semantic_vad_2",
    "semantic_vad_3",
    "semantic_vad_valid",
    "semantic_vad_age_ms",
    "asr_word_age_ms",
    "vap_p_now_0",
    "vap_p_now_1",
    "vap_p_future_0",
    "vap_p_future_1",
    "vap_valid",
    "vap_age_ms",
)
FEATURE_HASH = hashlib.sha256(json.dumps(FEATURE_NAMES).encode()).hexdigest()


def feature_vector(state, now_ns, rate):
    semantic_valid = len(state.semantic_vad) == 4
    values = [state.fast_features.get(key, 0) for key in FEATURE_NAMES[:4]]
    values += [
        max(0, (now_ns - state.last_speech_ns) / 1e6),
        float(state.playing),
        float(state.paused),
        len(state.draft.split()),
        state.queued_samples / rate * 1000,
        float(state.generating),
        state.context_version,
        len(state.user_text.split()),
    ]
    values += list(state.semantic_vad if semantic_valid else (0, 0, 0, 0))
    values += [
        float(semantic_valid),
        (now_ns - state.semantic_vad_ns) / 1e6 if semantic_valid else 0,
        (now_ns - state.last_word_ns) / 1e6 if state.last_word_ns else 0,
    ]
    values += [state.vap_features.get(key, 0) for key in FEATURE_NAMES[19:23]]
    values += [
        float(bool(state.vap_features)),
        (now_ns - state.vap_ns) / 1e6 if state.vap_ns else 0,
    ]
    return np.asarray(values, dtype=np.float32)
