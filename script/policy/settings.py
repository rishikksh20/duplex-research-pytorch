"""Training options are separate from the live specialist configuration."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.config import TorchDevice


class TrainingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest: Path
    output: Path
    objective: Literal["sft", "sft-wl", "grpo", "ppo"] = "sft"
    initial: Path | None = None
    seed: int = 42
    device: TorchDevice = "cpu"
    cpu_threads: int = Field(default=2, ge=1)
    hidden_size: int = Field(default=256, ge=4, le=1024)
    layers: int = Field(default=2, ge=1, le=4)
    epochs: int = Field(default=5, ge=1)
    batch_size: int = Field(default=16, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0)
    patience: int = Field(default=5, ge=1)
    window_weight: float = Field(default=0.5, ge=0)
    latency_weight: float = Field(default=0, ge=0)
    group_size: int = Field(default=8, ge=2)
    update_epochs: int = Field(default=2, ge=1)
    kl_weight: float = Field(default=0.02, ge=0)
