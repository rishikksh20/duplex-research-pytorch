"""Small action-dependent synthetic environment for Stage 2 algorithm checks.

It models context, draft/PCM delays and floor state. It does not synthesize
speech, model echo, or supply counterfactual human reactions (Stage 3).
"""

from dataclasses import dataclass

import numpy as np

from core.config import Config
from core.policy.actions import Decision
from core.policy.masks import ActionContext, legal_action
from core.policy.observations import ObservationSchema, observe
from core.state import State


@dataclass(frozen=True)
class Scenario:
    kind: str
    seed: int
    duration: int = 64
    family: str = "short"


class SyntheticEnvironment:
    def __init__(self, scenario):
        self.scenario = scenario
        rng = np.random.default_rng(scenario.seed)
        self.config = Config()
        self.state = State(gen_id=1)
        self.tick = 0
        self.llm_delay, self.tts_delay = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        self.draft_due = self.audio_due = None
        self.audio_is_ack = False
        self.remaining = 36 if scenario.kind != "question" else 0
        self.state.queued_samples = min(self.remaining, 3) * 1920
        self.state.record_history("user", "What is the capital of India?", 0)
        self.events = []
        self.speech_end = (
            40 if scenario.kind == "question" else 14 if scenario.family == "long" else 10
        )
        self.word_script = (
            {5: "hmm"}
            if scenario.kind == "acknowledgement"
            else {5: "Let me", 8: "finish", 12: "explaining."}
            if scenario.kind == "hesitation"
            else {5: "Sorry,", 7: "I mean", 11: "England."}
            if scenario.kind == "correction"
            else {3: "What is", 6: "two plus", 9: "two?"}
        )
        if scenario.family == "delayed":
            self.word_script = {tick + 2: text for tick, text in self.word_script.items()}
            self.speech_end += 2
        self._input()

    @property
    def now(self):
        return 10_000_000_000 + self.tick * 80_000_000

    def _input(self):
        state = self.state
        state.capture_sample = (self.tick + 1) * 1920
        active = (
            (0 <= self.tick < self.speech_end)
            if self.scenario.kind == "question"
            else (
                3 <= self.tick < (6 if self.scenario.kind == "acknowledgement" else self.speech_end)
            )
        )
        if active and not state.user_active:
            state.speech_start_ns = self.now
        state.user_active = active
        state.fast_features = {
            "user_rms": 0.05 if active else 0,
            "played_rms": 0.05 if state.playing else 0,
            "user_active": float(active),
            "overlap": float(active and state.playing),
        }
        state.fast_features_ns = self.now
        if active:
            state.last_speech_ns = self.now
            state.last_speech_sample = state.capture_sample
        if self.tick in self.word_script:
            state.user_text = (state.user_text + " " + self.word_script[self.tick]).strip()
            state.transcript_revision += 1
            state.context_version += 1
            state.last_word_ns = self.now
            state.waiting_for_asr = False

    def observation(self):
        return observe(self.state, self.now, self.config)

    def step(self, action):
        decision = Decision.from_indices(action)
        context = ActionContext.from_array(self.observation()["context"])
        if not legal_action(context, action):
            raise ValueError("Simulator received illegal action")
        state = self.state
        if decision.floor in {"PAUSE", "YIELD"} and state.playing:
            self.events.append({"kind": "stop", "tick": self.tick})
        if decision.floor == "PAUSE":
            state.paused = True
            state.pause_ns = self.now
            state.pause_text_length = state.draft_text_length
            state.pause_revision = state.draft_revision
        if decision.floor == "RESUME":
            state.paused = False
            self.events.append({"kind": "resume", "tick": self.tick})
        if decision.floor == "YIELD" or decision.generation != "IDLE":
            state.gen_id += 1
            state.draft = ""
            state.generating = state.synthesizing = state.generation_done = state.paused = False
            state.queued_samples = 0
            self.remaining = 0
            self.draft_due = self.audio_due = None
            state.waiting_for_asr = decision.generation == "IDLE"
        if decision.generation in {"DRAFT", "REVISE"}:
            state.waiting_for_asr = False
            state.generating = True
            state.draft_revision = state.transcript_revision
            state.draft_text_length = len(state.user_text)
            state.last_draft_ns = self.now
            state.revisions += 1
            self.draft_due = self.tick + self.llm_delay
            self.events.append({"kind": "draft", "tick": self.tick})
        if decision.emission == "EMIT" or decision.acknowledgement == "ACK":
            self.events.append(
                {
                    "kind": "emit" if decision.emission == "EMIT" else "ack",
                    "tick": self.tick,
                    "revision": state.draft_revision,
                }
            )
            state.recorded_user_length = len(state.user_text)
            if decision.emission == "EMIT":
                state.draft = ""
            self.audio_is_ack = decision.acknowledgement == "ACK"
            state.synthesizing = True
            state.last_ack_ns = self.now if decision.acknowledgement == "ACK" else state.last_ack_ns
            self.audio_due = self.tick + self.tts_delay
        state.last_policy_action = tuple(action)
        self.tick += 1
        if self.draft_due is not None and self.tick >= self.draft_due:
            state.draft = "A simulated complete response."
            state.generating = False
            state.generation_done = True
            self.draft_due = None
        if self.audio_due is not None and self.tick >= self.audio_due:
            state.synthesizing = False
            self.remaining = 3 if self.audio_is_ack else 12
            state.queued_samples = min(self.remaining, 3) * 1920
            self.audio_due = None
        elif self.remaining and not state.paused:
            self.remaining -= 1
            state.queued_samples = min(self.remaining, 3) * 1920
            if not self.remaining and not self.audio_is_ack:
                state.answered_revision = state.draft_revision
                state.generation_done = False
        self._input()

    def rewards(self):
        stops = [event["tick"] for event in self.events if event["kind"] == "stop"]
        emits = [event for event in self.events if event["kind"] == "emit"]
        wants_stop = self.scenario.kind == "correction"
        timely = any(3 <= tick <= 12 for tick in stops)
        false_stop = len(stops) if self.scenario.kind in {"acknowledgement", "hesitation"} else 0
        premature = sum(event["tick"] < self.speech_end for event in emits)
        corrected = any(
            e["revision"] >= len(self.word_script) and e["tick"] >= self.speech_end for e in emits
        )
        components = {
            "timely_stop": float(timely and wants_stop),
            "missed_stop": float(wants_stop and not timely),
            "false_stop": float(false_stop),
            "premature_emit": float(premature),
            "context_updated": float(corrected),
            "wasted_drafts": float(sum(e["kind"] == "draft" for e in self.events)),
            "appropriate_ack": float(
                self.scenario.kind == "question"
                and any(
                    e["kind"] == "ack" and 30 <= e["tick"] < self.speech_end for e in self.events
                )
            ),
        }
        score = (
            2 * components["timely_stop"]
            - 2 * components["missed_stop"]
            - 2 * false_stop
            - premature
            + 2 * corrected
            - 0.05 * components["wasted_drafts"]
            + 0.5 * components["appropriate_ack"]
        )
        return score, components


def demonstration(scenario, hold=False):
    from core.policy.rules import RuleBasedOrchestrator

    env = SyntheticEnvironment(scenario)
    teacher = RuleBasedOrchestrator(env.config)
    rows, labels, masks = [], [], []
    for _ in range(scenario.duration):
        observation = env.observation()
        decision = Decision() if hold else teacher.decide(env.state, env.now)
        action = decision.indices()
        context = ActionContext.from_array(observation["context"])
        if not legal_action(context, action):
            action = (0, 0, 0, 0)
        rows.append(observation)
        labels.append(action if not hold else (-1, -1, -1, -1))
        masks.append((not hold,) * 4)
        env.step(action)
    events = []
    if hold and scenario.kind in {"correction", "acknowledgement", "hesitation"}:
        events = [
            {
                "type": scenario.kind,
                "start_tick": 3,
                "end_tick": 16,
                "confidence": 1,
                "provenance": "synthetic_script",
                "objective": "stop",
                "want_event": scenario.kind == "correction",
            }
        ]
    schema = ObservationSchema()
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]} | {
        "target": np.asarray(labels, np.int64),
        "head_valid": np.asarray(masks, np.bool_),
        "schema_hash": np.asarray(schema.hash),
        "events": events,
        "path": "hold" if hold else "observed",
    }
