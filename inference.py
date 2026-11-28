"""Repository-root inference entrypoint for Stage 1."""

import argparse
import asyncio
import json

from core.config import load_config
from core.duplex import DuplexEngine
from core.registry import build_specialists
from core.utils.replay import load_scenario, replay_file, replay_scenario


async def run(args):
    interactive = args.ui and not args.config
    config = load_config(args.config or ["configs/mock.yaml"], args.set)
    if args.check_config:
        print(json.dumps(config.model_dump(mode="json"), indent=2))
        return
    if args.ui:
        from ui.server import serve

        await serve(config, interactive=interactive)
        return
    scenario = load_scenario(args.scenario) if args.scenario else None
    if not (args.mic or args.file or scenario):
        scenario = load_scenario("data/scenarios/basic.json")
    if scenario and config.models.asr.provider != "mock":
        raise ValueError("Scripted scenarios require the explicit mock ASR profile")
    if args.file and config.models.asr.provider == "mock":
        raise ValueError("File recognition requires a real ASR profile")
    playback = None
    if args.mic:
        if config.models.asr.provider == "mock":
            raise ValueError("Microphone recognition requires a real ASR profile")
        from core.live import LocalAudio

        playback = LocalAudio(config, args.device)
    specialists = build_specialists(
        config,
        scenario["events"] if scenario else None,
        scenario.get("response") if scenario else None,
    )
    engine = DuplexEngine(config, specialists, playback)
    try:
        await engine.start()
        if args.mic:
            print("Microphone active. Use headphones; Ctrl+C stops the session.")
            await playback.run(engine, args.duration)
            await engine.emergency_stop()
        elif args.file:
            await replay_file(engine, args.file)
        else:
            await replay_scenario(engine, scenario)
        await engine.finish_input()
        if not args.mic:
            await engine.wait_idle(args.timeout)
        print(f"Trace: {engine.trace.path}")
        for message in engine.state.history:
            if message.get("interrupted"):
                continue
            print(f"{message['role']}: {message['content']}")
    finally:
        await engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", help="YAML; repeat for ordered overlays")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scenario", help="Scripted mock arrival/activity JSON")
    source.add_argument("--file", help="Audio file, replayed at real-time pace")
    source.add_argument("--mic", action="store_true")
    source.add_argument("--ui", action="store_true", help="Launch the local browser streaming demo")
    parser.add_argument("--device", help="PortAudio device name")
    parser.add_argument("--duration", type=float, help="Optional microphone duration in seconds")
    parser.add_argument("--timeout", type=float, default=20, help="Post-input idle deadline")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
