"""Download Pocket once and write a local-only config and exported voice state."""

import argparse
import json
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

from core.utils.assets import sha256


def freeze_reference(value, references, api):
    if isinstance(value, dict):
        return {key: freeze_reference(item, references, api) for key, item in value.items()}
    if isinstance(value, list):
        return [freeze_reference(item, references, api) for item in value]
    if not isinstance(value, str):
        return value
    if value.startswith("hf://"):
        raw, separator, revision = value[5:].partition("@")
        organization, name, filename = raw.split("/", 2)
        repo_id = f"{organization}/{name}"
        info = api.model_info(repo_id, revision=revision if separator else None)
        path = hf_hub_download(repo_id, filename, revision=info.sha)
        references.append(
            {
                "repo_id": repo_id,
                "revision": info.sha,
                "path": str(Path(path).resolve()),
                "sha256": sha256(path),
            }
        )
        return str(Path(path).resolve())
    if value.startswith(("https://", "http://")):
        raise ValueError(f"Convert the model reference to a revision-pinned hf:// URI: {value}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--output-dir", default="assets/pocket")
    parser.add_argument("--overlay", default="configs/resolved-pocket.yaml")
    args = parser.parse_args()
    from pocket_tts import TTSModel, export_model_state

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = TTSModel.load_model()
    voice = model.get_state_for_audio_prompt(args.voice)
    export_model_state(voice, str(output / "voice.safetensors"))
    references = []
    local_config = freeze_reference(model.config.model_dump(), references, HfApi())
    (output / "config.yaml").write_text(yaml.safe_dump(local_config))
    (output / "references.json").write_text(json.dumps(references, indent=2))
    Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
    Path(args.overlay).write_text(
        yaml.safe_dump(
            {
                "models": {
                    "tts": {
                        "config_path": str(output / "config.yaml"),
                        "voice": str(output / "voice.safetensors"),
                    }
                }
            }
        )
    )
    print(f"Pocket preparation complete. Include --local {output} in prepare_assets.")


if __name__ == "__main__":
    main()
