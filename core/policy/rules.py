"""Deterministic Stage 1 policy; all timings are configurable hypotheses."""

import re

from core.config import Config
from core.policy.actions import Decision
from core.policy.utterance import (
    acoustic_pause_due,
    context_ready,
    floor_ready,
    interpret_utterance,
)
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
        meaningful = any(c.isalnum() for c in state.user_text) and not is_acknowledgement(
            state.user_text
        )
        fresh = any(c.isalnum() for c in state.pending_user_text) and not is_acknowledgement(
            state.pending_user_text
        )
        can_speak = floor_ready(state, now_ns, self.config)
        assembled = context_ready(state, now_ns, self.config)
        utterance = interpret_utterance(state.latest_user_text)
        if utterance.cancels:
            response = bool(
                state.generating
                or state.draft
                or state.synthesizing
                or state.queued_samples
                or state.render_pending_samples
                or state.paused
            )
            if response and not state.utterance_cancelled:
                # Explicit cancellation is independent of the text collection timer.
                return Decision(floor="YIELD")
            if utterance.kind == "cancel":
                if can_speak and assembled and state.transcript_revision > state.answered_revision:
                    return Decision(floor="YIELD")
                return Decision()
            if utterance.kind == "incomplete_switch" and not can_speak:
                return Decision()
        if state.paused:
            new_words = state.user_text[state.pause_text_length :]
            if (
                state.transcript_revision > state.pause_revision
                and new_words.strip()
                and not is_acknowledgement(new_words)
            ):
                return Decision(floor="YIELD", generation="REVISE") if assembled else Decision()
            if not state.user_active and is_acknowledgement(new_words):
                return Decision(floor="RESUME")
            if (now_ns - state.pause_ns) / 1e6 >= cfg.takeover_ms:
                # Acoustic takeover is not a new transcript. Cancel and wait;
                # regenerating here would answer the old question again.
                return Decision(floor="YIELD")
            return Decision()
        if (state.playing or state.synthesizing) and acoustic_pause_due(state, now_ns, self.config):
            return Decision(floor="PAUSE")
        updated = state.transcript_revision > state.draft_revision
        debounce = (now_ns - state.last_draft_ns) / 1e6 >= cfg.min_update_ms
        if state.waiting_for_asr:
            return Decision()
        if fresh and updated and not assembled:
            return Decision()
        if fresh and updated and (state.synthesizing or state.playing):
            if state.barge_in_pending and state.playing:
                # A short but meaningful overlap can arrive after the acoustic burst.
                # Give the renderer its short fade before invalidating this generation.
                return Decision(floor="PAUSE")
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
