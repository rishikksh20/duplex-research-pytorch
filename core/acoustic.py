"""Always-on fast acoustic features and optional frozen stereo VAP export."""

from collections import deque

import numpy as np

from core.config import AcousticConfig
from core.utils.audio import Resampler


class AcousticEncoder:
    def __init__(self, config: AcousticConfig, wire_hz: int = 24000):
        self.config = config
        self.user_resampler = Resampler(wire_hz, 16000)
        self.played_resampler = Resampler(wire_hz, 16000)
        self.limit = round(config.context_s * 16000)
        self.user: deque = deque(maxlen=self.limit)
        self.played: deque = deque(maxlen=self.limit)
        self.latest_played = np.empty(0, dtype=np.float32)
        self.model = None

    def load(self):
        if self.config.provider == "vap":
            import torch

            if not self.config.checkpoint:
                raise ValueError("VAP requires an exported TorchScript checkpoint")
            self.model = torch.jit.load(
                str(self.config.checkpoint), map_location=self.config.device
            )
            self.model.eval().requires_grad_(False)

    def push(self, user_pcm: np.ndarray, played_pcm: np.ndarray) -> dict[str, float]:
        user = self.user_resampler.push(user_pcm)
        played = self.played_resampler.push(played_pcm)
        self.user.extend(user.tolist())
        self.played.extend(played.tolist())
        rms = float(np.sqrt(np.mean(user_pcm**2))) if len(user_pcm) else 0.0
        assistant_rms = float(np.sqrt(np.mean(played_pcm**2))) if len(played_pcm) else 0.0
        return {
            "user_rms": rms,
            "played_rms": assistant_rms,
            "user_active": float(rms >= self.config.energy_threshold),
            "overlap": float(rms >= self.config.energy_threshold and assistant_rms > 0.001),
        }

    def snapshot(self) -> np.ndarray:
        # Both histories advance on capture, with zeros for unplayed output.
        data = np.zeros((1, 2, self.limit), dtype=np.float32)
        for channel, history in enumerate((self.user, self.played)):
            values = np.asarray(history, dtype=np.float32)
            if len(values):
                data[0, channel, -len(values) :] = values
        return data

    def infer(self, snapshot: np.ndarray) -> dict[str, float]:
        if self.model is None:
            return {}
        import torch

        with torch.inference_mode():
            output = self.model(torch.from_numpy(snapshot).to(self.config.device))
        result = {}
        for key in ("p_now", "p_future", "vad"):
            values = output[key][0, -1].detach().float().cpu().numpy().reshape(-1)
            if values.shape != (2,) or not np.isfinite(values).all():
                raise ValueError(f"VAP {key}: expected two finite speaker probabilities")
            result.update({f"vap_{key}_{i}": float(value) for i, value in enumerate(values)})
        return result
