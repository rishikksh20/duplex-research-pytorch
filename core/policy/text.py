"""Reserved runtime markers are metadata, never words for the speech model."""

import re

CONTROL_MARKER = re.compile(r"\[\s*interrupted\s*\]", re.IGNORECASE)


def spoken_text(text: str) -> str:
    return CONTROL_MARKER.sub(" ", text)


class SpeechTextFilter:
    """Strip reserved markers even when an LLM splits them across token chunks."""

    def __init__(self):
        self.pending = ""

    def push(self, text: str, *, final: bool = False) -> str:
        self.pending += text
        output = []
        while self.pending:
            start = self.pending.find("[")
            if start == -1:
                output.append(self.pending)
                self.pending = ""
                break
            output.append(self.pending[:start])
            self.pending = self.pending[start:]
            end = self.pending.find("]")
            if end != -1:
                candidate = self.pending[: end + 1]
                output.append(" " if CONTROL_MARKER.fullmatch(candidate) else candidate)
                self.pending = self.pending[end + 1 :]
                continue
            candidate = re.sub(r"\s+", "", self.pending).casefold()
            if "[interrupted]".startswith(candidate):
                self.pending = re.sub(r"\s+", " ", self.pending)
                if final:
                    # An unfinished reserved token must not escape at generation EOF.
                    self.pending = ""
                break
            output.append(self.pending[0])
            self.pending = self.pending[1:]
        return "".join(output)
