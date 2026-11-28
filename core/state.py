from collections import deque
from dataclasses import dataclass, field


@dataclass
class Segment:
    gen_id: int
    segment_id: int
    text: str
    played_samples: int = 0
    complete: bool = False
    interrupted: bool = False


@dataclass
class State:
    """Only DuplexEngine's reducer mutates this state."""

    gen_id: int = 0
    context_version: int = 0
    transcript_revision: int = 0
    answered_revision: int = 0
    draft_revision: int = 0
    capture_sample: int = 0
    user_text: str = ""
    recorded_user_length: int = 0
    draft: str = ""
    generating: bool = False
    generation_done: bool = False
    synthesizing: bool = False
    paused: bool = False
    pause_ns: int = 0
    pause_text_length: int = 0
    queued_samples: int = 0
    render_pending_samples: int = 0
    user_active: bool = False
    last_speech_ns: int = 0
    speech_start_ns: int = 0
    last_word_ns: int = 0
    last_draft_ns: int = 0
    last_ack_ns: int = 0
    revisions: int = 0
    semantic_vad: tuple[float, ...] = ()
    semantic_vad_ns: int = 0
    fast_features: dict[str, float] = field(default_factory=dict)
    vap_features: dict[str, float] = field(default_factory=dict)
    vap_ns: int = 0
    segments: dict[tuple[int, int], Segment] = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=64))
    stopped: bool = False

    @property
    def playing(self):
        return self.queued_samples + self.render_pending_samples > 0 and not self.paused

    def messages(self, system_prompt: str) -> list[dict[str, str]]:
        history = [{"role": "system", "content": system_prompt}]
        for message in self.history:
            if history[-1]["role"] == message["role"]:
                history[-1] = {
                    "role": message["role"],
                    "content": history[-1]["content"] + " " + message["content"],
                }
            else:
                history.append(message.copy())
        pending_user = self.user_text[self.recorded_user_length :].strip()
        if pending_user:
            if history[-1]["role"] == "user":
                history[-1]["content"] += " " + pending_user
            else:
                history.append({"role": "user", "content": pending_user})
        return history
