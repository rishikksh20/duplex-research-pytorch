"""Export an installed, pinned upstream VAP package with its full CPC/VAP state."""

import argparse
import json
from pathlib import Path

from core.utils.assets import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Complete matching VAP+CPC state dict")
    parser.add_argument("--output", default="assets/vap.ts")
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--context-seconds", type=float, default=2.5)
    args = parser.parse_args()
    import torch
    from vap.model import VapConfig, VapGPT

    model = VapGPT(VapConfig(load_pretrained=0)).eval().requires_grad_(False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)

    class Export(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, audio):
            result = self.model.probs(audio)
            return {key: result[key] for key in ("p_now", "p_future", "vad")}

    wrapper = Export(model)
    sample = torch.randn(1, 2, round(args.context_seconds * 16000)) * 0.01
    with torch.inference_mode():
        exported = torch.jit.trace(wrapper, sample, strict=False)
        for audio in (sample, sample.flip(1), torch.zeros_like(sample)):
            for key, value in wrapper(audio).items():
                torch.testing.assert_close(exported(audio)[key], value)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    exported.save(args.output)
    Path(args.output + ".json").write_text(
        json.dumps(
            {
                "source_revision": args.source_revision,
                "input_sha256": sha256(args.checkpoint),
                "output_sha256": sha256(args.output),
                "context_seconds": args.context_seconds,
                "channel_order": ["user", "actually_played_assistant"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
