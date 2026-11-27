"""Resolve/download HF assets and hash local files; never download on import."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from huggingface_hub import HfApi, snapshot_download

from core.config import load_config
from core.utils.assets import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", default=[])
    parser.add_argument("--download", action="store_true", help="Opt in to large model downloads")
    parser.add_argument("--local", action="append", default=[], help="File/directory to hash")
    parser.add_argument("--code-ref", action="append", default=[], metavar="NAME=COMMIT")
    parser.add_argument("--output", default="assets/manifest.json")
    parser.add_argument("--overlay", default="configs/resolved-assets.yaml")
    args = parser.parse_args()
    config = load_config(args.config or ["configs/local.yaml"])
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(ZoneInfo("Asia/Colombo")).isoformat(),
        "models": {},
        "files": [],
        "code_revisions": {},
        "dependency_lock_sha256": sha256("uv.lock"),
    }
    overlay = {"models": {}, "assets": {"manifest": str(Path(args.output).resolve())}}
    api = HfApi()
    local_paths = [Path(path) for path in args.local]
    for name, model in (("asr", config.models.asr), ("llm", config.models.llm)):
        if model.provider == "mock":
            continue
        repo_id = model.artifact if name == "asr" else model.id
        info = api.model_info(repo_id, revision=model.revision)
        manifest["models"][name] = {
            "repo_id": repo_id,
            "revision": info.sha,
            "license": getattr(info.card_data, "license", None),
            "url": f"https://huggingface.co/{repo_id}/tree/{info.sha}",
        }
        overlay["models"][name] = {"revision": info.sha}
        if args.download:
            local_paths.append(Path(snapshot_download(repo_id, revision=info.sha)))
    for name_ref in args.code_ref:
        name, separator, revision = name_ref.partition("=")
        if (
            not separator
            or len(revision) != 40
            or any(c not in "0123456789abcdef" for c in revision)
        ):
            parser.error("--code-ref requires NAME=<40-character commit SHA>")
        manifest["code_revisions"][name] = revision
    if config.models.acoustic.checkpoint:
        local_paths.append(config.models.acoustic.checkpoint)
    if config.models.tts.config_path:
        local_paths.append(Path(config.models.tts.config_path))
    if Path(config.models.tts.voice).is_file():
        local_paths.append(Path(config.models.tts.voice))
    files = set()
    # Include transitive Pocket weights/tokenizer files, not just the generated YAML.
    if config.models.tts.config_path:

        def collect_local(value):
            if isinstance(value, dict):
                for item in value.values():
                    collect_local(item)
            elif isinstance(value, list):
                for item in value:
                    collect_local(item)
            elif isinstance(value, str) and Path(value).is_file():
                local_paths.append(Path(value))

        collect_local(yaml.safe_load(Path(config.models.tts.config_path).read_text()))
    for path in local_paths:
        if not path.exists():
            raise FileNotFoundError(path)
        files.update(
            file.resolve()
            for file in (path.rglob("*") if path.is_dir() else [path])
            if file.is_file() and ".cache" not in file.parts
        )
    for path in sorted(files):
        manifest["files"].append(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
        )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(manifest, indent=2))
    Path(args.overlay).write_text(yaml.safe_dump(overlay, sort_keys=False))
    print(f"Manifest: {args.output}; overlay: {args.overlay}")
    if not args.download:
        print("Resolved revisions only; weights were not downloaded.")


if __name__ == "__main__":
    main()
