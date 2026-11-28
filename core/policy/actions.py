"""Stable action vocabulary shared by rules, checkpoints and training."""

import hashlib
import json
from dataclasses import dataclass

HEAD_NAMES = ("floor", "generation", "emission", "acknowledgement")
VOCABULARY = (
    ("HOLD", "PAUSE", "YIELD", "RESUME"),
    ("IDLE", "DRAFT", "REVISE"),
    ("WAIT", "EMIT"),
    ("NONE", "ACK"),
)
ACTION_HASH = hashlib.sha256(json.dumps(VOCABULARY).encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    floor: str = "HOLD"
    generation: str = "IDLE"
    emission: str = "WAIT"
    acknowledgement: str = "NONE"

    def indices(self):
        return tuple(
            values.index(getattr(self, name))
            for name, values in zip(HEAD_NAMES, VOCABULARY, strict=False)
        )

    @classmethod
    def from_indices(cls, indices):
        if len(indices) != 4 or any(
            not 0 <= int(value) < len(choices) or int(value) != value
            for value, choices in zip(indices, VOCABULARY, strict=False)
        ):
            raise ValueError("Invalid four-head action")
        return cls(
            *(choices[int(value)] for value, choices in zip(indices, VOCABULARY, strict=False))
        )
