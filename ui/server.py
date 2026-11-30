"""Loopback-only FastAPI/WebSocket test harness for frozen specialists and rules."""

import asyncio
import contextlib
import json
import logging
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.config import Config, merge
from core.duplex import DuplexEngine
from core.registry import build_specialists
from core.utils.memory import release_runtime_memory
from core.utils.platforms import host_profile
from core.utils.replay import load_scenario, replay_scenario
from ui.metrics import LatencyMetrics
from ui.models import ModelSelection, catalog, prepare_selection
from ui.playback import BrowserPlayback, Outbox
from ui.protocol import MicrophoneInput, StartRequest

STATIC = Path(__file__).parent / "static"
SCENARIOS = Path(__file__).parent.parent / "data" / "scenarios"
VISIBLE_EVENTS = {
    "model_ready",
    "user_onset",
    "asr",
    "draft",
    "draft_done",
    "commit",
    "tts_first_pcm",
    "played_text",
    "action",
    "pause",
    "interruption",
    "awaiting_asr",
    "flush",
    "playback_flushed",
    "output_pause",
    "barge_in_candidate",
    "utterance",
    "user_cancelled",
    "response_complete",
    "fault",
    "queue_overload",
    "stale_pcm_rejected",
    "llm_context",
}


def create_app(config: Config, interactive: bool = False) -> FastAPI:
    app = FastAPI(title="ADSD streaming and rule-based orchestration demo")
    app.state.busy = False
    app.state.preparation = None
    app.state.preparation_task = None
    app.state.prepared_config = None
    scenarios = {path.stem: path for path in SCENARIOS.glob("*.json")}
    mock = all(
        model.provider == "mock"
        for model in (config.models.asr, config.models.llm, config.models.tts)
    )
    mixed = (
        any(
            model.provider == "mock"
            for model in (config.models.asr, config.models.llm, config.models.tts)
        )
        and not mock
    )

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/setup")
    async def setup():
        return FileResponse(Path(__file__).parent / "README.md", media_type="text/plain")

    @app.get("/api/status")
    async def status():
        host = await asyncio.to_thread(host_profile, config)
        return {
            "mode": "mock" if mock else "mixed" if mixed else "real",
            "busy": app.state.busy,
            "interactive": interactive,
            "microphone_available": interactive or config.models.asr.provider != "mock",
            "scenario_available": interactive or mock,
            "host": host,
            "microphone_reason": (
                "Choose models/devices below. Start downloads missing files; later runs reuse them."
                if interactive
                else "Live transcription needs a real ASR profile. This launch uses mock ASR. "
                "Check your microphone below, then follow the real-model setup guide."
                if config.models.asr.provider == "mock"
                else "Speech recognition uses the configured Kyutai worker; it must be running."
                if config.models.asr.provider == "kyutai_rust"
                else f"Speech recognition uses the local {config.models.asr.provider} model."
            ),
            "launch_command": (
                "uv run --extra ui --extra models --extra mlx python inference.py --ui"
                if interactive
                else "uv run --extra ui --extra models python inference.py --ui "
                "--config configs/local.yaml --config configs/resolved-pocket.yaml "
                "--config configs/resolved-assets.yaml "
                f"--config {host['recommended_overlay']} --config configs/browser.yaml"
            ),
            "scenarios": sorted(scenarios),
            "models": {
                name: {
                    "provider": model.provider,
                    "id": getattr(model, "id", None),
                    "device": model.device,
                }
                for name, model in (
                    ("asr", config.models.asr),
                    ("llm", config.models.llm),
                    ("tts", config.models.tts),
                )
            },
            "frame_ms": config.runtime.audio_ms,
            "audio_max_ms": config.buffers.audio_max_ms,
            "silence_ms": config.scheduler.silence_ms,
            "context_window_ms": config.scheduler.context_window_ms,
            "barge_in_grace_ms": config.scheduler.barge_in_grace_ms,
        }

    @app.get("/api/models")
    async def model_options():
        return await asyncio.to_thread(catalog)

    @app.post("/api/models/prepare")
    async def prepare_models(selection: ModelSelection, request: Request):
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "Cross-origin setup is not allowed")
        if not interactive:
            raise HTTPException(
                400, "Restart with inference.py --ui without --config to use model selection"
            )
        if app.state.busy or (app.state.preparation_task and not app.state.preparation_task.done()):
            raise HTTPException(409, "Stop the current session or wait for model preparation")
        job = {
            "id": uuid.uuid4().hex,
            "state": "preparing",
            "message": "Checking selected devices…",
        }
        app.state.preparation = job
        app.state.prepared_config = None
        loop = asyncio.get_running_loop()

        def progress(message):
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(job.update, {"message": message})

        async def work():
            try:
                settings = await asyncio.to_thread(prepare_selection, config, selection, progress)
                app.state.prepared_config = settings
                job.update(
                    state="ready",
                    message="Models cached. Ready to load on the selected devices.",
                    models={
                        name: {
                            "provider": getattr(settings.models, name).provider,
                            "id": getattr(settings.models, name).id,
                            "device": getattr(settings.models, name).device,
                        }
                        for name in ("asr", "llm", "tts")
                    },
                )
            except Exception as exc:
                job.update(state="error", message=str(exc))

        app.state.preparation_task = asyncio.create_task(work(), name="prepare-demo-models")
        return job

    @app.get("/api/models/preparation/{job_id}")
    async def preparation_status(job_id: str):
        job = app.state.preparation
        if job is None or job["id"] != job_id:
            raise HTTPException(404, "This model selection expired; prepare it again")
        return job

    @app.websocket("/ws")
    async def session(socket: WebSocket):
        # A local microphone endpoint must not accept cross-origin browser requests.
        origin = socket.headers.get("origin")
        if origin and urlsplit(origin).netloc != socket.headers.get("host"):
            await socket.close(code=1008)
            return
        await socket.accept()
        if app.state.preparation_task and not app.state.preparation_task.done():
            await socket.send_json(
                {"type": "error", "message": "Models are preparing; wait for setup to finish."}
            )
            await socket.close(code=1008)
            return
        if app.state.busy:
            await socket.send_json({"type": "error", "message": "Another session is active."})
            await socket.close(code=1008)
            return
        app.state.busy = True
        engine = None
        tasks = []
        sender = None
        outbox = Outbox()
        metrics = LatencyMetrics()
        playback = None
        try:
            request = StartRequest.model_validate(
                await asyncio.wait_for(socket.receive_json(), timeout=10)
            )
            selected_config = config
            if interactive and request.mode == "microphone":
                job = app.state.preparation
                if not job or request.prepared_id != job["id"] or job["state"] != "ready":
                    raise ValueError("Prepare the selected models before starting the microphone")
                selected_config = app.state.prepared_config
            if request.mode == "scenario" and (not mock or request.scenario not in scenarios):
                raise ValueError("Choose an available fixture with the all-mock profile")
            if request.mode == "microphone" and selected_config.models.asr.provider == "mock":
                raise ValueError("Microphone recognition requires a real ASR profile")
            scenario = (
                load_scenario(scenarios[request.scenario]) if request.mode == "scenario" else None
            )
            settings = Config.model_validate(
                merge(
                    selected_config.model_dump(),
                    {
                        "transport": {"type": "websocket"},
                        "scheduler": {
                            "silence_ms": request.silence_ms,
                            "semantic_silence_ms": request.silence_ms,
                            **{
                                name: getattr(request, name)
                                for name in ("context_window_ms", "barge_in_grace_ms")
                                if getattr(request, name) is not None
                            },
                        },
                        "models": {"asr": {"silence_ms": request.silence_ms}},
                    },
                )
            )
            playback = BrowserPlayback(
                outbox, max(1, settings.buffers.audio_max_ms // settings.runtime.audio_ms)
            )

            async def send_messages():
                while True:
                    _, _, message = await outbox.queue.get()
                    try:
                        if message["type"] == "audio" and message["gen_id"] != playback.active_gen:
                            continue
                        await socket.send_json(message)
                    finally:
                        outbox.queue.task_done()

            sender = asyncio.create_task(send_messages(), name="browser-send")

            def observe(event):
                metrics.observe(event)
                if event["kind"] == "conversation":
                    outbox.emit({"type": "conversation", "entry": event["entry"]})
                if event["kind"] in VISIBLE_EVENTS:
                    outbox.emit({"type": "event", "event": event})
                if event["kind"] == "policy_tick":
                    state = engine.state
                    outbox.emit(
                        {
                            "type": "snapshot",
                            "state": {
                                "gen_id": state.gen_id,
                                "transcript": state.user_text,
                                "pending_user_text": state.pending_user_text,
                                "draft": state.draft,
                                "playing": state.playing,
                                "paused": state.paused,
                                "output_paused": state.output_paused,
                                "waiting_for_asr": state.waiting_for_asr,
                                "generating": state.generating,
                                "queued_ms": round(state.queued_samples / 24, 1),
                                "user_rms": state.fast_features.get("user_rms", 0),
                                "assistant_rms": state.fast_features.get("played_rms", 0),
                                "history": list(state.history),
                                "prompt_context": state.prompt_context,
                            },
                            "metrics": metrics.snapshot(),
                        }
                    )

            engine = DuplexEngine(
                settings,
                build_specialists(
                    settings,
                    scenario["events"] if scenario else None,
                    scenario.get("response") if scenario else None,
                ),
                playback,
                observer=observe,
            )
            outbox.emit({"type": "status", "message": "Loading frozen specialists…"}, 0)
            await engine.start()
            outbox.emit(
                {
                    "type": "ready",
                    "playback_consumption": True,
                    "mode": request.mode,
                    "sample_rate": 24000,
                    "frame_ms": settings.runtime.audio_ms,
                    "audio_max_ms": settings.buffers.audio_max_ms,
                    "trace": str(engine.trace.path),
                },
                0,
            )
            microphone = MicrophoneInput(request.sample_rate, settings.runtime.audio_ms)
            next_scenarios = asyncio.Queue(maxsize=1)
            scenario_running = scenario is not None

            async def receive_messages():
                nonlocal scenario_running
                while True:
                    message = json.loads(await socket.receive_text())
                    if not isinstance(message, dict):
                        raise ValueError("Expected an object message")
                    kind = message.get("type")
                    if kind == "mic" and request.mode == "microphone":
                        await microphone.push(message, engine)
                    elif kind == "played":
                        await playback.acknowledge(message)
                    elif kind == "consumed":
                        await playback.consumed(message)
                    elif kind == "flushed":
                        await playback.flushed(message.get("gen_id"))
                    elif kind == "interrupt":
                        await engine.interrupt()
                    elif kind in {"pause", "resume"}:
                        await engine.pause_output(kind == "pause")
                    elif kind == "stop":
                        await engine.emergency_stop()
                        return
                    elif kind == "next_scenario" and request.mode == "scenario":
                        name = message.get("scenario")
                        if scenario_running or name not in scenarios:
                            raise ValueError(
                                "Wait for this scripted turn to finish and choose a fixture"
                            )
                        scenario_running = True
                        next_scenarios.put_nowait(name)
                    else:
                        raise ValueError(f"Unsupported message for this session: {kind}")

            async def produce_scenario():
                nonlocal scenario_running
                current = scenario
                while True:
                    await replay_scenario(engine, current)
                    await engine.wait_idle(20)
                    scenario_running = False
                    outbox.emit(
                        {
                            "type": "complete",
                            "metrics": metrics.snapshot(),
                            "history": list(engine.state.history),
                            "trace": str(engine.trace.path),
                        }
                    )
                    # Keep the engine, ASR stream, model instances and history alive
                    # until Stop. No EOF is injected between scripted turns.
                    name = await next_scenarios.get()
                    current = load_scenario(scenarios[name])
                    engine.models.asr.schedule(current["events"], engine.state.capture_sample)
                    engine.models.llm.response = current.get("response", "Four.")

            tasks = [
                asyncio.create_task(receive_messages(), name="browser-receive"),
                asyncio.create_task(playback.watchdog(), name="browser-playback-watchdog"),
                asyncio.create_task(engine.failed.wait(), name="browser-engine-failure"),
            ]
            if scenario:
                tasks.append(asyncio.create_task(produce_scenario(), name="browser-scenario"))
            done, _ = await asyncio.wait([sender, *tasks], return_when=asyncio.FIRST_COMPLETED)
            if engine.error:
                raise RuntimeError(str(engine.error)) from engine.error
            for task in done:
                task.result()
            await asyncio.wait_for(outbox.queue.join(), timeout=2)
        except (WebSocketDisconnect, ConnectionError):
            pass
        except Exception as exc:
            if sender:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
            with contextlib.suppress(Exception):
                await socket.send_json({"type": "error", "message": str(exc)})
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if sender:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
            try:
                if engine:
                    if engine.trace:
                        engine.trace.observer = None
                    if playback:
                        playback.closed = True
                    await engine.close()
            finally:
                engine = None
                try:
                    await asyncio.to_thread(release_runtime_memory)
                except Exception:
                    logging.getLogger(__name__).exception("Post-session memory cleanup failed")
                with contextlib.suppress(Exception):
                    await socket.close()
                app.state.busy = False

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


async def serve(config: Config, interactive: bool = False):
    import uvicorn

    if config.transport.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This unauthenticated local demo must bind to loopback")
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(config, interactive=interactive),
            host=config.transport.host,
            port=config.transport.port,
            ws_max_size=65536,
        )
    )
    await server.serve()
