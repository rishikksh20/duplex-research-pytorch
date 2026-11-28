"""Run synthetic Stage 1 scenarios or summarize a real-model event trace."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from core.config import load_config
from core.duplex import DuplexEngine
from core.registry import build_specialists
from core.utils.replay import load_scenario, replay_scenario


def quantiles(values):
    if not values:
        return {"count": 0, "p50": None, "p95": None}
    return {
        "count": len(values),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def summarize(path: Path) -> dict:
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    ticks = [event["duration_ms"] for event in events if event["kind"] == "policy_tick"]
    capture = [event for event in events if event["kind"] == "capture"]
    gaps = []
    cursor = 0
    for event in capture:
        if cursor != event["capture_sample"]:
            gaps.append(event["capture_sample"])
        cursor = event["capture_sample"] + event["samples"]
    timings = {
        "draft_to_commit_ms": [],
        "commit_to_first_played_ms": [],
        "first_partial_ms": [],
        "response_onset_ms": [],
    }
    first_capture = capture[0]["observed_ns"] if capture else None
    first_partial = next(
        (event for event in events if event["kind"] == "asr" and event["event"]["kind"] == "word"),
        None,
    )
    if first_capture and first_partial:
        timings["first_partial_ms"].append((first_partial["observed_ns"] - first_capture) / 1e6)
    drafts, commits, played = {}, {}, set()
    last_speech_end_ns = None
    for event in events:
        kind, now = event["kind"], event["observed_ns"]
        gen_id = event.get("generation_id")
        if kind == "capture" and event["user_active"]:
            last_speech_end_ns = now + event["samples"] / 24000 * 1e9
        if kind == "draft":
            drafts.setdefault(gen_id, now)
        if kind == "commit":
            commits.setdefault((gen_id, event["segment_id"]), now)
            if gen_id in drafts:
                timings["draft_to_commit_ms"].append((now - drafts.pop(gen_id)) / 1e6)
        if kind == "played":
            key = (gen_id, event["segment_id"])
            if key in commits:
                # ACK is at packet end; estimate onset at its beginning.
                onset = now - event["samples"] / 24000 * 1e9
                timings["commit_to_first_played_ms"].append((onset - commits.pop(key)) / 1e6)
                if gen_id not in played and last_speech_end_ns:
                    timings["response_onset_ms"].append((onset - last_speech_end_ns) / 1e6)
                played.add(gen_id)
    return {
        "trace": str(path),
        "kind": "Stage 1 infrastructure measurements",
        "policy_compute_ms": quantiles(ticks),
        **{key: quantiles(value) for key, value in timings.items()},
        "captured_samples": cursor,
        "capture_gaps": gaps,
        "capture_packets_during_playback": sum(event["during_playback"] for event in capture),
        "stale_pcm_rejected": sum(event["kind"] == "stale_pcm_rejected" for event in events),
        "audio_starvation_events": sum(event["kind"] == "audio_starvation" for event in events),
        "within_phrase_playback_gap_ms": quantiles(
            [event["gap_ms"] for event in events if event["kind"] == "playback_timing"]
        ),
        "queue_overload_events": sum(event["kind"] == "queue_overload" for event in events),
        "faults": [event for event in events if event["kind"] in {"fault", "shutdown_fault"}],
        "peak_rss_kib": next(
            (event["peak_rss_kib"] for event in reversed(events) if event["kind"] == "resources"),
            None,
        ),
        "note": "Mock tones/simulated playout are not speech quality or GPU benchmarks.",
    }


async def run_suite(args):
    config = load_config(args.config or ["configs/mock.yaml"])
    if any(
        model.provider != "mock"
        for model in (config.models.asr, config.models.llm, config.models.tts)
    ):
        raise ValueError("The synthetic suite requires all three explicit mock providers")
    reports = []
    paths = await asyncio.to_thread(lambda: sorted(Path(args.scenarios).glob("*.json")))
    for path in paths:
        scenario = load_scenario(path)
        models = build_specialists(config, scenario["events"], scenario.get("response"))
        engine = DuplexEngine(config, models)
        try:
            await engine.start()
            await replay_scenario(engine, scenario)
            await engine.finish_input()
            await engine.wait_idle(15)
        finally:
            await engine.close()
        report = summarize(engine.trace.path)
        report["scenario"] = scenario["name"]
        reports.append(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append")
    parser.add_argument("--scenarios", default="data/scenarios")
    parser.add_argument("--trace", type=Path, help="Summarize an existing run instead")
    parser.add_argument("--output", default="runs/stage1-report.json")
    args = parser.parse_args()
    reports = [summarize(args.trace)] if args.trace else asyncio.run(run_suite(args))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
