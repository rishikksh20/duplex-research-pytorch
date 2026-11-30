from collections import deque
from dataclasses import dataclass, field

from core.policy.context import conversation_messages


@dataclass
class Segment:
    gen_id: int
    segment_id: int
    text: str
    played_samples: int = 0
    complete: bool = False
    interrupted: bool = False
    input_timing: dict = field(default_factory=dict)


@dataclass
class State:
    """Only DuplexEngine's reducer mutates this state."""

    gen_id: int = 0
    context_version: int = 0
    transcript_revision: int = 0
    answered_revision: int = 0
    draft_revision: int = 0
    draft_text_length: int = 0
    capture_sample: int = 0
    last_speech_sample: int = 0
    asr_processed_sample: int = 0
    asr_progress_ns: int = 0
    asr_pending_word: bool = False
    user_text: str = ""
    recorded_user_length: int = 0
    draft: str = ""
    generating: bool = False
    generation_done: bool = False
    synthesizing: bool = False
    paused: bool = False
    output_paused: bool = False
    pause_ns: int = 0
    pause_text_length: int = 0
    pause_revision: int = 0
    pause_capture_sample: int = 0
    waiting_for_asr: bool = False
    interrupted_reply: bool = False
    queued_samples: int = 0
    render_pending_samples: int = 0
    user_active: bool = False
    last_speech_ns: int = 0
    speech_start_ns: int = 0
    last_word_ns: int = 0
    context_pending_ns: int = 0
    context_updated_ns: int = 0
    utterance_start_length: int = 0
    utterance_capture_sample: int = 0
    utterance_cancelled: bool = False
    barge_in_pending: bool = False
    barge_in_ns: int = 0
    last_draft_ns: int = 0
    last_ack_ns: int = 0
    last_policy_action: tuple[int, ...] = (0, 0, 0, 0)
    policy_semantics: dict = field(default_factory=dict)
    revisions: int = 0
    semantic_vad: tuple[float, ...] = ()
    semantic_vad_ns: int = 0
    fast_features: dict[str, float] = field(default_factory=dict)
    fast_features_ns: int = 0
    vap_features: dict[str, float] = field(default_factory=dict)
    vap_ns: int = 0
    segments: dict[tuple[int, int], Segment] = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=64))
    history_sequence: int = 0
    prompt_context: dict = field(default_factory=dict)
    input_timing: dict = field(default_factory=dict)
    response_timing: dict = field(default_factory=dict)
    response_timing_committed: bool = False
    stopped: bool = False

    @property
    def playing(self):
        return (
            self.queued_samples + self.render_pending_samples > 0
            and not self.paused
            and not self.output_paused
        )

    @property
    def pending_user_text(self):
        return self.user_text[self.recorded_user_length :].strip()

    @property
    def latest_user_text(self):
        return self.user_text[max(self.recorded_user_length, self.utterance_start_length) :].strip()

    def record_history(self, role, content, generation_id, **metadata):
        """Keep late playback receipts with their response, before newer user input."""
        record = {"role": role, "content": content, "generation_id": generation_id, **metadata}
        entries = list(self.history)
        replacement = None
        if role == "assistant" and not metadata.get("interrupted"):
            replacement = next(
                (
                    entry
                    for entry in entries
                    if entry.get("interrupted")
                    and entry.get("generation_id") == generation_id
                    and entry.get("segment_id") == metadata.get("segment_id")
                ),
                None,
            )
            entries = [
                entry
                for entry in entries
                if not (
                    entry.get("interrupted")
                    and entry.get("generation_id") == generation_id
                    and entry.get("segment_id") == metadata.get("segment_id")
                )
            ]
        if replacement:
            record["entry_id"] = replacement["entry_id"]
        else:
            self.history_sequence += 1
            record["entry_id"] = self.history_sequence
        index = next(
            (i for i, entry in enumerate(entries) if entry.get("generation_id", 0) > generation_id),
            len(entries),
        )
        entries.insert(index, record)
        self.history.clear()
        self.history.extend(entries[-self.history.maxlen :])
        return record

    def messages(self, system_prompt: str) -> list[dict[str, str]]:
        before = self.user_text[self.recorded_user_length : self.utterance_start_length].strip()
        pending = "\n\n".join(part for part in (before, self.latest_user_text) if part)
        return conversation_messages(self.history, pending, system_prompt, self.interrupted_reply)
