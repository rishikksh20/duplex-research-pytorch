"""Causal text assembly and narrow spoken cancellation rules, not semantic ASR."""

import re
from dataclasses import dataclass

START = re.compile(
    r"^\s*(?:(?:please|okay|ok|actually|wait|sorry)[,\s]+)*"
    r"(?P<command>stop|cancel|never\s*mind)\b",
    re.IGNORECASE,
)
REPLACEMENT = re.compile(
    r"\b(?:explain|describe|tell|show|teach|discuss|summarize|answer|help|talk)\b",
    re.IGNORECASE,
)
NOUN_PHRASE = re.compile(r"^\s*stop\s+(?:signs?|lights?|distance|motion\s+animation)\b", re.I)


@dataclass(frozen=True)
class Utterance:
    raw: str
    kind: str = "request"
    prompt: str = ""
    replacement: str = ""

    @property
    def cancels(self):
        return self.kind in {"cancel", "switch", "incomplete_switch"}


def interpret_utterance(text: str) -> Utterance:
    """Only split a leading cancellation followed by a positive request verb.

    Negated stops and ordinary queries retain their exact text. The raw stream
    is never rewritten; the derived clause boundary is only for LLM context.
    """
    raw = text.strip()
    start = START.match(raw)
    if not start or NOUN_PHRASE.match(raw):
        return Utterance(raw, prompt=raw)
    for match in REPLACEMENT.finditer(raw, start.end()):
        before = raw[start.end() : match.start()]
        if re.search(r"\b(?:to|from|not|never|don't|do not)\s*$", before, re.I):
            continue
        prefix = re.sub(
            r"(?:[\s,;:.]|\b(?:and|then|instead|now))+$", "", raw[: match.start()], flags=re.I
        )
        replacement = raw[match.start() :].strip()
        payload = raw[match.end() :].strip(" \t\n,.;:!?")
        kind = "switch" if any(c.isalnum() for c in payload) else "incomplete_switch"
        return Utterance(raw, kind, f"{prefix}. {replacement}", replacement)
    return Utterance(raw, "cancel", raw)


def context_ready(state, now_ns, config):
    """Coalesce recent words, with a bounded wait during continuous arrivals."""
    delay = config.scheduler.context_window_ms
    updated = state.context_updated_ns or state.last_word_ns
    if not delay or not updated:
        return True
    quiet = (now_ns - updated) / 1e6 >= delay
    bounded = state.context_pending_ns and (
        (now_ns - state.context_pending_ns) / 1e6 >= max(640, delay)
    )
    return bool(quiet or bounded)


def floor_ready(state, now_ns, config):
    silence = config.scheduler.silence_ms
    semantic = config.models.asr.semantic_vad
    if (
        semantic.enabled
        and len(state.semantic_vad) == 4
        and (now_ns - state.semantic_vad_ns) / 1e6 < 400
        and state.semantic_vad[semantic.head_index] >= semantic.threshold
    ):
        silence = config.scheduler.semantic_silence_ms
    if re.search(r"(?:do not|don't) interrupt|let me finish", state.user_text.lower()):
        silence = max(silence, 1200)
    ready = not state.user_active and not state.waiting_for_asr
    ready &= (now_ns - state.last_speech_ns) / 1e6 >= silence
    if config.models.asr.provider == "nemotron":
        boundary = min(
            state.capture_sample,
            state.last_speech_sample + config.models.asr.silence_ms * 24,
        )
        ready &= state.asr_processed_sample >= boundary and not state.asr_pending_word
    return bool(ready)


def acoustic_pause_due(state, now_ns, config):
    if not state.user_active:
        return False
    if not state.barge_in_pending:
        return not state.barge_in_ns  # Untracked legacy state, or an acknowledged overlap.
    return (now_ns - state.barge_in_ns) / 1e6 >= config.scheduler.barge_in_grace_ms
