"""Pure conditional legality, including the effects of earlier action heads."""

from dataclasses import asdict, dataclass

import numpy as np

from core.policy.actions import Decision
from core.policy.phrases import phrase_from_draft
from core.policy.rules import is_acknowledgement


@dataclass(frozen=True)
class ActionContext:
    stopped: bool = False
    paused: bool = False
    response: bool = False
    generating: bool = False
    synthesizing: bool = False
    playing: bool = False
    pending: bool = False
    newer: bool = False
    valid_generation: bool = False
    phrase: bool = False
    room: bool = True
    asr_ready: bool = True
    user_active: bool = False
    ack_ready: bool = False

    def array(self):
        return np.asarray(list(asdict(self).values()), dtype=np.bool_)

    @classmethod
    def from_array(cls, row):
        if len(row) != len(cls.__dataclass_fields__):
            raise ValueError("Action context schema mismatch")
        return cls(*(bool(value) for value in row))


CONTEXT_NAMES = tuple(ActionContext.__dataclass_fields__)


def action_context(state, now_ns, config):
    fresh = (
        bool(state.pending_user_text.strip())
        and any(c.isalnum() for c in state.pending_user_text)
        and not is_acknowledgement(state.pending_user_text)
    )
    response = bool(
        state.generating
        or state.draft.strip()
        or state.synthesizing
        or state.playing
        or state.paused
    )
    ready = not state.waiting_for_asr
    if config.models.asr.provider == "nemotron":
        boundary = min(
            state.capture_sample,
            state.last_speech_sample + config.models.asr.silence_ms * 24,
        )
        ready &= state.asr_processed_sample >= boundary and not state.asr_pending_word
    return ActionContext(
        stopped=state.stopped,
        paused=state.paused,
        response=response,
        generating=state.generating,
        synthesizing=state.synthesizing,
        playing=state.playing,
        pending=fresh
        and not state.waiting_for_asr
        and state.transcript_revision > state.answered_revision,
        newer=fresh
        and not state.waiting_for_asr
        and state.transcript_revision > state.draft_revision,
        valid_generation=response
        and not (fresh and state.transcript_revision > state.draft_revision),
        phrase=bool(phrase_from_draft(state.draft, state.generation_done, config)[0]),
        room=(state.queued_samples + state.render_pending_samples)
        < config.buffers.audio_max_ms * config.audio.wire_hz // 1000,
        asr_ready=bool(ready),
        user_active=state.user_active,
        ack_ready=(now_ns - state.last_ack_ns) / 1e6 >= config.scheduler.ack_cooldown_ms
        and (now_ns - state.speech_start_ns) / 1e6 >= config.scheduler.ack_after_ms,
    )


def head_mask(context: ActionContext, prefix: tuple[int, ...]):
    """No-op is index zero on every head, including stopped sessions."""
    head = len(prefix)
    if head not in range(4):
        raise ValueError("Expected a prefix of zero to three heads")
    sizes = (4, 3, 2, 2)
    if context.stopped:
        return (True, *((False,) * (sizes[head] - 1)))
    if head == 0:
        return (
            True,
            context.response and not context.paused,
            context.response,
            context.paused and context.valid_generation and context.asr_ready,
        )
    floor = prefix[0]
    blocked = floor in (1, 3) or (context.paused and floor != 2)
    if head == 1:
        return (
            True,
            not blocked and context.pending and not context.response,
            not blocked and context.newer and context.response,
        )
    generation = prefix[1]
    if head == 2:
        return (
            True,
            floor in (0, 3)
            and generation == 0
            and (not context.paused or floor == 3)
            and context.phrase
            and context.valid_generation
            and not context.synthesizing
            and context.room
            and context.asr_ready,
        )
    return (
        True,
        floor == 0
        and generation == 0
        and prefix[2] == 0
        and not context.paused
        and not context.playing
        and not context.generating
        and not context.synthesizing
        and context.user_active
        and context.ack_ready,
    )


def action_masks(context, action):
    action = tuple(int(value) for value in action)
    Decision.from_indices(action)
    return tuple(head_mask(context, action[:head]) for head in range(4))


def legal_action(context, action):
    return all(
        mask[index] for mask, index in zip(action_masks(context, action), action, strict=False)
    )
