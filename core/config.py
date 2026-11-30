"""Strict application settings; overlays are merged before validation."""

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[int, Field(gt=0)]
TorchDevice = Annotated[str, Field(pattern=r"^(cpu|mps|cuda(?::[0-9]+)?)$")]
CudaOrCPU = Annotated[str, Field(pattern=r"^(cpu|cuda(?::[0-9]+)?)$")]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeConfig(Settings):
    audio_ms: Positive = 20
    policy_ms: Positive = 80
    max_sessions: Literal[1] = 1
    queue_size: Positive = 128
    worker_queue_size: Positive = 4
    cancel_timeout_s: float = Field(default=5, gt=0)
    queue_timeout_s: float = Field(default=2, gt=0)
    cpu_threads: Positive = 2


class AudioConfig(Settings):
    wire_hz: Literal[24000] = 24000
    acoustic_hz: Literal[16000] = 16000
    aec: Literal["none", "browser"] = "none"


class SemanticVADConfig(Settings):
    enabled: bool = True
    head_index: int = Field(default=2, ge=0, le=3)
    threshold: float = Field(default=0.5, ge=0, le=1)


class FlushConfig(Settings):
    enabled: bool = False
    mode: Literal["marker_drain"] = "marker_drain"
    timeout_ms: Positive = 1000


class WorkerConfig(Settings):
    command: list[str] = Field(default_factory=list)
    startup_timeout_s: float = Field(default=60, gt=0)


class ASRConfig(Settings):
    provider: Literal["mock", "kyutai_rust", "whisper", "mlx_whisper", "nemotron"] = "mock"
    id: str = "kyutai/stt-1b-en_fr"
    artifact: str = "kyutai/stt-1b-en_fr-candle"
    revision: str | None = None
    device: str = "cuda"
    checkpoint_path: str | None = None
    window_s: float = Field(default=6, ge=1, le=15)
    silence_ms: int = Field(default=640, ge=160, le=2000)
    url: str = "ws://127.0.0.1:8080/api/asr-streaming"
    api_key_env: str = "KYUTAI_API_KEY"
    sample_rate: Literal[24000] = 24000
    frame_ms: Literal[80] = 80
    streaming_chunk_ms: Literal[80, 160, 560, 1120] = 80
    nominal_delay_ms: Positive = 500
    semantic_vad: SemanticVADConfig = Field(default_factory=SemanticVADConfig)
    flush: FlushConfig = Field(default_factory=FlushConfig)
    fallback: None = None
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    connect_timeout_s: float = Field(default=10, gt=0)

    @model_validator(mode="after")
    def worker_device_matches(self) -> Self:
        if (
            self.provider == "kyutai_rust"
            and self.device != "cpu"
            and "--cpu" in self.worker.command
        ):
            raise ValueError(
                "ASR requests an accelerator but the owned worker command contains --cpu"
            )
        return self


class AcousticConfig(Settings):
    provider: Literal["energy", "vap"] = "energy"
    device: str = "cpu"
    checkpoint: Path | None = None
    update_ms: Positive = 80
    fast_vad: bool = True
    energy_threshold: float = Field(default=0.012, gt=0)
    context_s: float = Field(default=2.5, ge=0.5, le=20)


class LLMConfig(Settings):
    provider: Literal["mock", "hf", "mlx"] = "mock"
    id: str = "LiquidAI/LFM3-1.7B"
    device: TorchDevice | Literal["mlx"] = "cuda"
    checkpoint_path: str | None = None
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "bfloat16"
    attn_implementation: Literal["eager", "sdpa"] | None = None
    context: Positive = 4096
    max_new_tokens: Positive = 256
    temperature: float = Field(default=0.2, ge=0)
    repetition_penalty: float = Field(default=1, ge=1, le=2)
    revision: str | None = None
    trust_remote_code: bool = False
    local_files_only: bool = True
    enable_thinking: bool = False
    system_prompt: str = "You are a helpful voice assistant. Answer concisely."


class TTSConfig(Settings):
    provider: Literal["mock", "pocket", "pocket_mlx"] = "mock"
    id: str = "kyutai/pocket-tts"
    device: CudaOrCPU | Literal["mlx"] = "cpu"
    checkpoint_path: str | None = None
    voice: str = "alba"
    revision: str | None = None
    config_path: str | None = None


class ModelsConfig(Settings):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    acoustic: AcousticConfig = Field(default_factory=AcousticConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)


class BufferConfig(Settings):
    draft_tokens: Positive = 24
    text_lead_ms: Positive = 800
    audio_target_ms: Positive = 120
    audio_max_ms: Positive = 240


class SchedulerConfig(Settings):
    min_update_ms: Positive = 240
    context_window_ms: int = Field(default=160, ge=0, le=1000)
    barge_in_grace_ms: int = Field(default=160, ge=0, le=400)
    speculate: bool = True
    speculative_tts: Literal[False] = False
    max_revisions: Positive = 4
    silence_ms: Positive = 640
    semantic_silence_ms: Positive = 240
    takeover_ms: Positive = 800
    ack_cooldown_ms: Positive = 4000
    ack_after_ms: Positive = 2400
    words_per_second: float = Field(default=3, gt=0)


class PolicyConfig(Settings):
    type: Literal["heuristic", "gru"] = "heuristic"
    feature_version: Literal[2] = 2
    checkpoint: Path | None = None
    mode: Literal["control", "shadow"] = "control"
    record: bool = False
    device: TorchDevice = "cpu"
    semantic_checkpoint: Path | None = None
    semantic_model_id: str | None = None
    semantic_revision: str | None = None
    semantic_dim: int = Field(default=0, ge=0, le=512)
    fail_safe: Literal["heuristic"] = "heuristic"

    @model_validator(mode="after")
    def policy_assets(self) -> Self:
        if self.type == "gru" and self.checkpoint is None:
            raise ValueError("GRU policy requires an explicit checkpoint directory")
        if self.type == "heuristic" and (self.checkpoint or self.mode == "shadow"):
            raise ValueError("Checkpoint/shadow mode requires policy.type=gru")
        if self.semantic_dim and not (
            self.semantic_checkpoint
            and self.semantic_model_id
            and self.semantic_revision
            and len(self.semantic_revision) == 40
            and all(c in "0123456789abcdef" for c in self.semantic_revision)
        ):
            raise ValueError("Semantic features require a pinned local encoder and model identity")
        if self.semantic_checkpoint and not self.semantic_dim:
            raise ValueError("Set semantic_dim for the selected semantic encoder")
        return self


class TransportConfig(Settings):
    type: Literal["local", "websocket"] = "local"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, gt=0, le=65535)


class LoggingConfig(Settings):
    trace_dir: Path = Path("runs")
    save_audio: Literal[False] = False
    feature_chunk_ticks: Positive = 1024


class AssetConfig(Settings):
    manifest: Path | None = None
    require_manifest: bool = False


class Config(Settings):
    schema_version: Literal[2] = 2
    seed: int = 42
    language: Literal["en", "fr"] = "en"
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    buffers: BufferConfig = Field(default_factory=BufferConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    assets: AssetConfig = Field(default_factory=AssetConfig)

    @model_validator(mode="after")
    def compatible(self) -> Self:
        if (
            self.policy.record or self.policy.type == "gru" or self.policy.semantic_dim
        ) and self.runtime.policy_ms != 80:
            raise ValueError("Stage 2 policy observations require 80 ms decision ticks")
        if self.runtime.policy_ms % self.runtime.audio_ms:
            raise ValueError("policy_ms must be a multiple of audio_ms")
        if 80 % self.runtime.audio_ms or self.audio.wire_hz * self.runtime.audio_ms % 1000:
            raise ValueError("capture frames must divide the 80 ms ASR frame exactly")
        if self.buffers.audio_max_ms < self.buffers.audio_target_ms:
            raise ValueError("audio_max_ms must be >= audio_target_ms")
        if self.buffers.audio_max_ms < self.runtime.audio_ms:
            raise ValueError("audio_max_ms must fit at least one capture packet")
        if self.models.asr.flush.enabled:
            raise ValueError("Live flush is unverified for Stage 1; leave flush.enabled=false")
        if self.models.acoustic.provider == "vap" and not self.models.acoustic.checkpoint:
            raise ValueError("VAP requires a local checkpoint")
        if self.models.asr.provider == "nemotron" and self.language != "en":
            raise ValueError("This Nemotron checkpoint is English-only")
        if self.language != "en" and self.models.tts.provider in {"pocket", "pocket_mlx"}:
            raise ValueError(
                "This Pocket voice profile is English-only; select a validated profile"
            )
        for model, mlx_provider in (
            (self.models.asr, "mlx_whisper"),
            (self.models.llm, "mlx"),
            (self.models.tts, "pocket_mlx"),
        ):
            if model.provider == mlx_provider and model.device != "mlx":
                raise ValueError(f"{mlx_provider} requires device=mlx")
            if model.device == "mlx" and model.provider != mlx_provider:
                raise ValueError(f"{model.provider} cannot run with device=mlx")
        return self


def merge(base: dict, overlay: dict) -> dict:
    out = base.copy()
    for key, value in overlay.items():
        out[key] = (
            merge(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else value
        )
    return out


def load_config(paths: list[str | Path], overrides: list[str] | None = None) -> Config:
    raw: dict = {}
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(
                f"Config not found: {path}. For the browser demo use "
                "'uv run --extra ui --extra models python inference.py --ui' "
                "and choose models/devices on the page."
            )
        value = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected a YAML mapping")
        raw = merge(raw, value)
    for override in overrides or []:
        key, sep, value = override.partition("=")
        if not sep or not key or any(not part for part in key.split(".")):
            raise ValueError(f"Expected dotted.key=value, got {override!r}")
        branch = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            branch = {part: branch}
        raw = merge(raw, branch)
    return Config.model_validate(raw)
