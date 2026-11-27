# Model assets

Weights, downloaded code and generated manifests are ignored by Git. Use
`uv run python -m script.prepare_assets --help` for immutable Hugging Face revision
resolution and local SHA-256 manifests. The Hugging Face cache can live outside
the repository. A VAP export includes both VAP and CPC parameters.

The Rust worker additionally needs its own pinned source/toolchain, reviewed
TOML, and model/tokenizer/Mimi paths. An application YAML is not a server TOML.
