"""Deterministic Stage 1 policy; all timings are configurable hypotheses."""

import re

from core.config import Config
from core.policy.actions import Decision
from core.state import State

ACK_WORDS = {"hmm", "hm", "mhm", "mm", "uh", "huh", "right", "yes", "yeah", "okay", "ok"}


def is_acknowledgement(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and len(words) <= 3 and all(word in ACK_WORDS for word in words)


class RuleBasedOrchestrator:
    def __init__(self, config: Config):
        self.config = config

    def decide(self, state: State, now_ns: int) -> Decision:
        if state.output_paused:
            return Decision()
        cfg = self.config.scheduler
        silence_ms = (now_ns - state.last_speech_ns) / 1e6
        meaningful = any(c.isalnum() for c in state.user_text) and not is_acknowledgement(
            state.user_text
        )
        fresh = any(c.isalnum() for c in state.pending_user_text) and not is_acknowledgement(
            state.pending_user_text
        )
        semantic_ready = (
            self.config.models.asr.semantic_vad.enabled
            and len(state.semantic_vad) == 4
            and (now_ns - state.semantic_vad_ns) / 1e6 < 400
            and state.semantic_vad[self.config.models.asr.semantic_vad.head_index]
            >= self.config.models.asr.semantic_vad.threshold
        )
        silence_needed = cfg.semantic_silence_ms if semantic_ready else cfg.silence_ms
        if re.search(r"(?:do not|don't) interrupt|let me finish", state.user_text.lower()):
            silence_needed = max(silence_needed, 1200)
        asr_ready = True
        if self.config.models.asr.provider == "nemotron":
            boundary = min(
                state.capture_sample,
                state.last_speech_sample + self.config.models.asr.silence_ms * 24,
            )
            asr_ready = state.asr_processed_sample >= boundary and not state.asr_pending_word
        can_speak = (
            not state.user_active
            and not state.waiting_for_asr
            and asr_ready
            and silence_ms >= silence_needed
        )
        if state.paused:
            new_words = state.user_text[state.pause_text_length :]
            if (
                state.transcript_revision > state.pause_revision
                and new_words.strip()
                and not is_acknowledgement(new_words)
            ):
                return Decision(floor="YIELD", generation="REVISE")
            if not state.user_active and is_acknowledgement(new_words):
                return Decision(floor="RESUME")
            if (now_ns - state.pause_ns) / 1e6 >= cfg.takeover_ms:
                # Acoustic takeover is not a new transcript. Cancel and wait;
                # regenerating here would answer the old question again.
                return Decision(floor="YIELD")
            return Decision()
        if state.user_active and state.playing:
            return Decision(floor="PAUSE")
        updated = state.transcript_revision > state.draft_revision
        debounce = (now_ns - state.last_draft_ns) / 1e6 >= cfg.min_update_ms
        if state.waiting_for_asr:
            return Decision()
        if fresh and updated and (state.synthesizing or state.playing):
            return Decision(floor="YIELD", generation="REVISE")
        if (
            meaningful
            and fresh
            and updated
            and debounce
            and not state.synthesizing
            and not state.playing
        ):
            if state.generating or state.draft:
                if state.revisions < cfg.max_revisions or can_speak:
                    return Decision(generation="REVISE")
                return Decision(floor="YIELD")
            elif state.transcript_revision > state.answered_revision and (
                (cfg.speculate and state.revisions < cfg.max_revisions) or can_speak
            ):
                return Decision(generation="DRAFT")
        if can_speak and state.draft.strip() and not state.synthesizing:
            return Decision(emission="EMIT")
        if (
            state.user_active
            and not state.generating
            and not state.synthesizing
            and not state.queued_samples
            and not state.render_pending_samples
            and (now_ns - state.speech_start_ns) / 1e6 >= cfg.ack_after_ms
            and (now_ns - state.last_ack_ns) / 1e6 >= cfg.ack_cooldown_ms
        ):
            return Decision(acknowledgement="ACK")
        return Decision()
