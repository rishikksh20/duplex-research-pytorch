import asyncio

import numpy as np
import pytest

from core.config import Config
from core.duplex import DuplexEngine
from core.playback import Packet
from core.policy.phrases import phrase_from_draft
from core.state import Segment
from core.utils.trace import Trace
from ui.playback import BrowserPlayback, Outbox


async def test_consumed_audio_returns_credits_without_confirming_heard_text(tmp_path):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    playback = BrowserPlayback(Outbox(), capacity=1)
    engine = DuplexEngine(config, playback=playback)
    engine.trace = Trace(config)
    await playback.start(engine._reduce)
    packet = Packet(0, 1, 1, np.zeros(480, dtype=np.float32), True)
    engine.state.segments[(0, 1)] = Segment(0, 1, "A complete sentence.")
    engine.state.generation_done = True
    receipt = asyncio.get_running_loop().create_future()
    try:
        await engine._reduce("pcm", (packet, receipt))
        assert receipt.result()
        await playback.consumed({"gen_id": 0, "seq": 1})
        await engine._reduce("tts_done", 0)
        assert engine.state.queued_samples == 0
        assert engine.state.render_pending_samples == 480
        assert engine.state.playing and engine.state.generation_done
        assert not engine.state.history
        # The output-latency ACK is still outstanding, but buffer credit is free.
        assert engine.audio_space.is_set()
        await playback.acknowledge({"gen_id": 0, "seq": 1})
        assert engine.state.render_pending_samples == 0
        assert engine.state.history[-1]["content"] == "A complete sentence."
        assert not engine.state.generation_done
    finally:
        await playback.close()
        engine.trace.close()


async def test_consumption_receipts_are_ordered_and_bounded_even_if_played_acks_stop():
    playback = BrowserPlayback(Outbox(), capacity=2)
    events = []

    async def notify(kind, payload):
        events.append(kind)

    await playback.start(notify)
    playback.enqueue(Packet(0, 1, 1, np.zeros(480, dtype=np.float32)))
    playback.enqueue(Packet(0, 1, 2, np.zeros(480, dtype=np.float32)))
    with pytest.raises(ValueError, match="order"):
        await playback.consumed({"gen_id": 0, "seq": 2})
    for sequence in range(1, 9):
        await playback.consumed({"gen_id": 0, "seq": sequence})
        with pytest.raises(ValueError, match="Duplicate"):
            await playback.consumed({"gen_id": 0, "seq": sequence})
        if sequence < 7:
            playback.enqueue(Packet(0, 1, sequence + 2, np.zeros(480, dtype=np.float32)))
    assert len(playback.pending) == 8
    with pytest.raises(RuntimeError, match="credits exhausted"):
        playback.enqueue(Packet(0, 1, 9, np.zeros(480, dtype=np.float32)))
    assert "played" not in events


async def test_old_generation_consumption_cannot_release_new_generation_audio(tmp_path):
    config = Config.model_validate({"logging": {"trace_dir": tmp_path}})
    playback = BrowserPlayback(Outbox())
    engine = DuplexEngine(config, playback=playback)
    engine.trace = Trace(config)
    await playback.start(engine._reduce)
    try:
        first = Packet(0, 1, 1, np.zeros(480, dtype=np.float32))
        receipt = asyncio.get_running_loop().create_future()
        await engine._reduce("pcm", (first, receipt))
        await engine._invalidate("test")
        second = Packet(1, 2, 2, np.zeros(480, dtype=np.float32))
        receipt = asyncio.get_running_loop().create_future()
        await engine._reduce("pcm", (second, receipt))
        await playback.consumed({"gen_id": 0, "seq": 1})
        assert engine.state.queued_samples == 480
        assert engine.state.render_pending_samples == 0
        await playback.flushed(1)
        assert 1 not in playback.consumed_sequences
        assert 2 in playback.pending
    finally:
        await playback.close()
        engine.trace.close()


async def test_render_gaps_use_browser_frames_and_ignore_intentional_pauses():
    playback = BrowserPlayback(Outbox())
    timings = []

    async def notify(kind, payload):
        if kind == "playback_timing":
            timings.append(payload)

    await playback.start(notify)
    for sequence, start in ((1, 0), (2, 480), (3, 1200), (4, 5000)):
        if sequence == 4:
            playback.pause()
            playback.resume()
        playback.enqueue(Packet(0, 1, sequence, np.zeros(480, dtype=np.float32)))
        await playback.consumed(
            {
                "gen_id": 0,
                "seq": sequence,
                "render_start_frame": start,
                "render_frame": start + 480,
                "render_sample_rate": 24000,
            }
        )
    assert [item["gap_ms"] for item in timings] == [0, 10]


def test_demo_phrase_window_preserves_a_sentence_instead_of_two_word_restarts():
    config = Config.model_validate({"buffers": {"text_lead_ms": 4000, "draft_tokens": 64}})
    sentence = "The assistant can speak naturally with a complete sentence."
    phrase, rest = phrase_from_draft(sentence, True, config)
    assert phrase == sentence and not rest
    assert phrase_from_draft("Four. Another sentence.", False, config)[0] == "Four."
