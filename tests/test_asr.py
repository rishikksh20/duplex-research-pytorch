import asyncio
import time

import msgpack
import numpy as np
import pytest

from core.asr.kyutai import KyutaiASR
from core.asr.mock import MockASR
from core.config import ASRConfig


class Socket:
    def __init__(self):
        self.messages = []

    async def send(self, value):
        self.messages.append(msgpack.unpackb(value, raw=False))


async def test_kyutai_aggregation_never_drops_capture():
    adapter = KyutaiASR(ASRConfig())
    adapter.socket = Socket()
    for i in range(7):
        await adapter.push(np.full(480, i, dtype=np.float32), i * 480)
    assert len(adapter.socket.messages) == 1
    np.testing.assert_array_equal(adapter.socket.messages[0]["pcm"], np.repeat(range(4), 480))
    assert adapter.received_samples == 3360
    assert len(adapter.framer.pending) == 1440
    assert not await adapter.request_flush(3360)
    with pytest.raises(ValueError, match="gap"):
        await adapter.push(np.zeros(480, dtype=np.float32), 999)


def test_protocol_alignment_vad_and_boundaries():
    adapter = KyutaiASR(ASRConfig())
    now = time.monotonic_ns()
    word = adapter.normalize({"type": "Word", "text": "hello", "start_time": 0.5}, now)
    assert word.start_sample == 12000  # no second subtraction of nominal ASR delay
    assert word.observed_ns == now
    assert not word.probabilities
    assert adapter.normalize({"type": "EndWord", "stop_time": 0.75}, now).kind == "end_word"
    step = adapter.normalize({"type": "Step", "prs": [0.1, 0.2, 0.3, 0.4]}, now)
    assert step.kind == "semantic_vad"
    assert adapter.capabilities.semantic_vad
    bad = adapter.normalize({"type": "Step", "prs": [float("nan")]}, now)
    assert bad.probabilities == ()
    assert not adapter.capabilities.semantic_vad
    assert adapter.normalize({"type": "Marker", "id": 7}, now).metadata["id"] == 7
    with pytest.raises(RuntimeError, match="no free channels"):
        adapter.normalize({"type": "Error", "message": "no free channels"}, now)


async def test_mock_arrival_does_not_expose_future_words():
    adapter = MockASR([{"at_sample": 1920, "text": "future"}])
    await adapter.push(np.zeros(480, dtype=np.float32), 0)
    assert adapter.queue.empty()
    for i in range(1, 4):
        await adapter.push(np.zeros(480, dtype=np.float32), i * 480)
    event = await asyncio.wait_for(anext(adapter.events()), 1)
    assert event.text == "future"
