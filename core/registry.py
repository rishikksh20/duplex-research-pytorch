"""Provider construction is explicit; no automatic model fallback."""

from dataclasses import dataclass

from core.acoustic import AcousticEncoder
from core.asr.kyutai import KyutaiASR
from core.asr.mock import MockASR
from core.asr.nemotron import NemotronASR
from core.asr.whisper import WhisperASR
from core.config import Config
from core.interfaces import ASR, LLM, TTS
from core.llm.huggingface import HuggingFaceLLM
from core.llm.mlx import MLXLLM
from core.llm.mock import MockLLM
from core.tts.mlx import MLXPocketTTS
from core.tts.mock import MockTTS
from core.tts.pocket import PocketTTS


@dataclass
class Specialists:
    asr: ASR
    llm: LLM
    tts: TTS
    acoustic: AcousticEncoder


def build_specialists(
    config: Config, mock_events: list[dict] | None = None, mock_response: str | None = None
) -> Specialists:
    runtime = config.runtime
    asr_factories = {
        "mock": lambda: MockASR(mock_events, runtime.queue_size),
        "kyutai_rust": lambda: KyutaiASR(config.models.asr, runtime.queue_size),
        "nemotron": lambda: NemotronASR(
            config.models.asr, runtime.queue_size, runtime.cancel_timeout_s
        ),
        "whisper": lambda: WhisperASR(
            config.models.asr, runtime.queue_size, runtime.cancel_timeout_s
        ),
        "mlx_whisper": lambda: WhisperASR(
            config.models.asr, runtime.queue_size, runtime.cancel_timeout_s
        ),
    }
    llm_factories = {
        "mock": lambda: MockLLM(**({"response": mock_response} if mock_response else {})),
        "hf": lambda: HuggingFaceLLM(
            config.models.llm, runtime.worker_queue_size, runtime.cancel_timeout_s
        ),
        "mlx": lambda: MLXLLM(
            config.models.llm, runtime.worker_queue_size, runtime.cancel_timeout_s
        ),
    }
    tts_factories = {
        "mock": MockTTS,
        "pocket": lambda: PocketTTS(
            config.models.tts, runtime.worker_queue_size, runtime.cancel_timeout_s
        ),
        "pocket_mlx": lambda: MLXPocketTTS(
            config.models.tts, runtime.worker_queue_size, runtime.cancel_timeout_s
        ),
    }
    return Specialists(
        asr_factories[config.models.asr.provider](),
        llm_factories[config.models.llm.provider](),
        tts_factories[config.models.tts.provider](),
        AcousticEncoder(config.models.acoustic, config.audio.wire_hz),
    )
