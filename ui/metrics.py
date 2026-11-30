"""Bounded timing summaries; server-clock and client-reported metrics stay distinct."""

from collections import defaultdict, deque

import numpy as np


class LatencyMetrics:
    def __init__(self):
        self.values = defaultdict(lambda: deque(maxlen=256))
        self.generation = {}
        self.segments = {}
        self.capture_ns = None
        self.last_speech_end_ns = None
        self.first_partial = False
        self.first_played = set()
        self.first_audio = set()
        self.inputs = {}
        self.input_turn = None
        self.started_ns = None

    def observe(self, event):
        now = event["observed_ns"]
        self.started_ns = self.started_ns or now
        kind = event["kind"]
        gen = event.get("generation_id")
        if kind == "capture":
            self.capture_ns = self.capture_ns or now
            timing = event.get("input_timing", {})
            if timing and timing["turn_id"] != self.input_turn:
                self.input_turn = timing["turn_id"]
                self.capture_ns = timing["start_ns"]
                self.first_partial = False
            if event["user_active"]:
                self.last_speech_end_ns = event.get("available_ns", now)
        elif kind == "asr" and event["event"]["kind"] == "word":
            if self.capture_ns and not self.first_partial:
                self.values["asr_first_partial_ms"].append((now - self.capture_ns) / 1e6)
                self.first_partial = True
        elif kind == "action" and event["generation"] in {"DRAFT", "REVISE"}:
            # A new/revised response gets a generation ID in the following flush event.
            self.next_generation_start = now
        elif kind == "flush":
            if event["reason"] in {"new_response", "revise", "yield"}:
                self.generation[event["next_generation_id"]] = getattr(
                    self, "next_generation_start", now
                )
        elif kind == "draft" and gen in self.generation:
            self.values["llm_first_text_ms"].append((now - self.generation.pop(gen)) / 1e6)
        elif kind == "commit":
            self.segments[(gen, event["segment_id"])] = now
            if event.get("input_timing") and gen not in self.inputs:
                self.inputs[gen] = dict(event["input_timing"])
        elif kind == "tts_first_pcm":
            start = self.segments.pop((gen, event["segment_id"]), None)
            if start is not None:
                self.values["tts_first_pcm_ms"].append((event["available_ns"] - start) / 1e6)
            if gen not in self.first_audio and gen in self.inputs:
                self.first_audio.add(gen)
                timing = self.inputs[gen]
                elapsed = event["available_ns"] - timing["end_ns"]
                if elapsed >= 0:
                    self.values["speech_end_to_tts_ms"].append(elapsed / 1e6)
                    self.values["speech_start_to_tts_ms"].append(
                        (event["available_ns"] - timing["start_ns"]) / 1e6
                    )
        elif kind == "played" and gen not in self.first_played:
            self.first_played.add(gen)
            if gen in self.inputs:
                self.values["turn_to_playback_ack_ms"].append(
                    (now - self.inputs[gen]["end_ns"]) / 1e6
                )
        elif kind == "policy_tick":
            self.values["rule_compute_ms"].append(event["duration_ms"])
        elif kind == "playback_timing":
            self.values["playback_gap_ms"].append(event["gap_ms"])
        for mapping in (self.generation, self.segments, self.inputs):
            while len(mapping) > 64:
                mapping.pop(next(iter(mapping)))
        for generations in (self.first_played, self.first_audio):
            if len(generations) > 64:
                generations.remove(min(generations))

    def snapshot(self):
        return {
            key: {
                "count": len(values),
                "latest": round(values[-1], 2),
                "p50": round(float(np.percentile(values, 50)), 2),
                "p95": round(float(np.percentile(values, 95)), 2),
            }
            for key, values in self.values.items()
            if values
        }
