"""Build voice-model context from user speech and confirmed complete played text."""

from core.policy.text import spoken_text
from core.policy.utterance import interpret_utterance


def fit_conversation(messages, encode, token_count, context, reserve):
    """Keep the system and newest request; evict only whole older turns if needed.

    Tokenize once in the usual case. Long sessions use a logarithmic search with
    the provider's actual chat template, rather than a word/character estimate.
    This never summarizes, truncates a request, or reuses a model cache.
    """
    budget = context - reserve
    encoded = encode(messages)
    dropped = 0
    if token_count(encoded) > budget:
        starts = [i for i, message in enumerate(messages) if message["role"] == "user"]
        if not starts:
            raise ValueError("Context budget exceeded by the system prompt")
        newest = [messages[0], *messages[starts[-1] :]]
        encoded = encode(newest)
        if token_count(encoded) > budget:
            raise ValueError("Latest request exceeds the context budget; shorten this request")
        low, high = 0, len(starts) - 1
        while low < high:
            middle = (low + high) // 2
            candidate = encode([messages[0], *messages[starts[middle] :]])
            if token_count(candidate) <= budget:
                high = middle
                encoded = candidate
            else:
                low = middle + 1
        dropped = starts[low] - 1
    return encoded, {
        "input_tokens": token_count(encoded),
        "context_tokens": context,
        "reserved_output_tokens": reserve,
        "included_messages": len(messages) - dropped - 1,
        "omitted_messages": dropped,
    }


VOICE_GUIDANCE = (
    "User messages are streaming speech transcripts and may omit punctuation. "
    "Interpret the whole latest request using the conversation. "
    "When the user stops one topic and requests another, discontinue the old explanation "
    "and answer the replacement request. For example, 'stop thermodynamics explain motion' "
    "means explain motion instead. 'Don't stop explaining motion' and 'explain stopping "
    "distance' are not cancellation commands. If a replacement request lacks its subject, "
    "ask one brief clarification. Do not treat every occurrence of the word stop as an "
    "instruction to become silent. Return only words intended to be spoken aloud."
)

CORRECTION_GUIDANCE = (
    "The user spoke again while you were responding. Treat the latest user utterance "
    "as a correction or follow-up, using earlier context where needed. Answer the "
    "updated request directly; do not restart the previous answer. "
    "Return only words intended to be spoken aloud."
)


def conversation_messages(history, pending_user: str, system_prompt: str, correction: bool):
    system_prompt += "\n" + VOICE_GUIDANCE
    if correction:
        system_prompt += "\n" + CORRECTION_GUIDANCE
    messages = [{"role": "system", "content": system_prompt}]
    for message in history:
        if message.get("interrupted"):
            continue
        content = spoken_text(message["content"]).strip()
        if message["role"] == "user":
            content = "\n\n".join(
                interpret_utterance(part).prompt for part in content.split("\n\n")
            )
        if not content:
            continue
        if messages[-1]["role"] == message["role"]:
            separator = " " if message["role"] == "assistant" else "\n\n"
            messages[-1]["content"] += separator + content
        else:
            messages.append({"role": message["role"], "content": content})
    pending_user = spoken_text(pending_user).strip()
    pending_user = "\n\n".join(
        interpret_utterance(part).prompt for part in pending_user.split("\n\n")
    )
    if pending_user:
        if messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n\n" + pending_user
        else:
            messages.append({"role": "user", "content": pending_user})
    return messages
