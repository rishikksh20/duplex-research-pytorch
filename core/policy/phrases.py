"""Phrase commitment boundaries and estimated speech lead."""

import re

from core.config import Config


def phrase_from_draft(text: str, done: bool, config: Config) -> tuple[str, str]:
    """Prefer punctuation, otherwise a complete word boundary within spoken lead."""
    limit = max(1, int(config.buffers.text_lead_ms / 1000 * config.scheduler.words_per_second))
    matches = list(re.finditer(r"\S+\s+|\S+$", text))
    complete = [m for m in matches if m.group()[-1].isspace() or done]
    if not complete:
        return "", text
    take = min(limit, len(complete))
    for i, match in enumerate(complete[:take]):
        if re.search(r"[.!?;:]\s*$", match.group()):
            take = i + 1
            break
    if take < limit and not done and not re.search(r"[.!?;:]\s*$", complete[take - 1].group()):
        return "", text
    end = complete[take - 1].end()
    return text[:end].strip(), text[end:]
