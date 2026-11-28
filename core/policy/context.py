"""Build voice-model context from user speech and confirmed complete played text."""

from core.policy.text import spoken_text

CORRECTION_GUIDANCE = (
    "The user spoke again while you were responding. Treat the latest user utterance "
    "as a correction or follow-up, using earlier context where needed. Answer the "
    "updated request directly; do not restart the previous answer. "
    "Return only words intended to be spoken aloud."
)


def conversation_messages(history, pending_user: str, system_prompt: str, correction: bool):
    if correction:
        system_prompt += "\n" + CORRECTION_GUIDANCE
    messages = [{"role": "system", "content": system_prompt}]
    for message in history:
        if message.get("interrupted"):
            continue
        content = spoken_text(message["content"]).strip()
        if not content:
            continue
        if messages[-1]["role"] == message["role"]:
            separator = " " if message["role"] == "assistant" else "\n\n"
            messages[-1]["content"] += separator + content
        else:
            messages.append({"role": message["role"], "content": content})
    pending_user = spoken_text(pending_user).strip()
    if pending_user:
        if messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n\n" + pending_user
        else:
            messages.append({"role": "user", "content": pending_user})
    return messages
