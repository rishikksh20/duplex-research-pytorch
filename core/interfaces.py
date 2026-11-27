"""Provider-neutral, session-owned streaming contracts."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Capabilities:
    incremental_text: bool = False
    cancel: bool = False
    word_alignment: bool = False
    prefix_cache: bool = False
    semantic_vad: bool = False
    live_flush: bool = False
    device: str = "cpu"


@dataclass(frozen=True)
class ASREvent:
    kind: str
    observed_ns: int
    text: str = ""
    start_sample: int | None = None
    end_sample: int | None = None
    probabilities: tuple[float, ...] = ()
    epoch: int = 0
    metadata: dict = field(default_factory=dict)


class ASR(Protocol):
    capabilities: Capabilities

    async def start(self) -> None: ...
    async def push(self, pcm: np.ndarray, capture_sample: int) -> None: ...
    def events(self) -> AsyncIterator[ASREvent]: ...
    async def request_flush(self, boundary_sample: int) -> bool: ...
    async def finish(self) -> None: ...
    async def close(self) -> None: ...


class LLM(Protocol):
    capabilities: Capabilities

    async def start(self) -> None: ...
    def stream(
        self, messages: list[dict[str, str]], gen_id: int, max_tokens: int
    ) -> AsyncIterator[str]: ...
    async def cancel(self, gen_id: int) -> None: ...
    async def close(self) -> None: ...


class TTS(Protocol):
    capabilities: Capabilities
    sample_rate: int

    async def start(self) -> None: ...
    def stream(self, phrase: str, gen_id: int) -> AsyncIterator[np.ndarray]: ...
    async def cancel(self, gen_id: int) -> None: ...
    async def close(self) -> None: ...
