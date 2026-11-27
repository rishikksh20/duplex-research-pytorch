"""Decisions issued by the rule-based orchestrator."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    floor: str = "HOLD"
    generation: str = "IDLE"
    emission: str = "WAIT"
    acknowledgement: str = "NONE"
