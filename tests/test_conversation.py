import pytest

from core.policy.context import fit_conversation
from core.state import State


def turns():
    return [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "recent question"},
        {"role": "assistant", "content": "recent answer"},
        {"role": "user", "content": "what about that?"},
    ]


def test_context_fits_actual_template_without_retaining_orphan_assistant_turns():
    messages = turns()
    calls = []

    def encode(items):
        calls.append(items)
        return "|".join(f"{m['role']}:{m['content']}" for m in items)

    # Sufficient space: no repeated tokenization or history change.
    full, report = fit_conversation(messages, encode, len, 1024, 64)
    assert len(calls) == 1 and report["omitted_messages"] == 0
    assert "old answer" in full and report["included_messages"] == 5
    # Reserve response tokens and remove a whole old exchange only.
    allowed = len(encode([messages[0], *messages[3:]]))
    fitted, report = fit_conversation(messages, encode, len, allowed + 64, 64)
    assert fitted == encode([messages[0], *messages[3:]])
    assert report["omitted_messages"] == 2
    assert report["input_tokens"] + 64 <= report["context_tokens"]
    assert "what about that?" in fitted and "system:rules" in fitted
    with pytest.raises(ValueError, match="Latest request exceeds"):
        fit_conversation(messages, encode, len, 10, 4)


def test_history_ids_replace_interrupted_receipts_and_fresh_sessions_are_isolated():
    state = State()
    state.record_history("user", "Explain motion", 1)
    partial = state.record_history("assistant", "", 1, segment_id=1, interrupted=True)
    state.record_history("user", "And speed?", 2)
    complete = state.record_history("assistant", "Motion is a change in position.", 1, segment_id=1)
    assert partial["entry_id"] == complete["entry_id"]
    assert [message["role"] for message in state.history] == ["user", "assistant", "user"]
    assert not any(message.get("interrupted") for message in state.history)
    assert State().history_sequence == 0 and not State().history
