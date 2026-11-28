# Adaptive Delayed-Stream Duplex

ADSD coordinates frozen ASR, acoustic, language, and speech models through a
deterministic streaming controller. The Stage 1 runtime provides
continuous capture, speculative drafting, delayed phrase commitment, cancellable
playback, causal telemetry, and a reproducible project foundation.

Stage 2 adds opt-in GRU controller learning: causal datasets, conditional action
masks, supervised learning, Window Likelihood, synthetic GRPO/RLVR and optional
PPO. The browser demo continues to use rules by default. Speech specialists stay
frozen. See [Stage 2 usage](docs/stage2-usage.md) for training and shadow mode.

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. Run from the repository root:

```bash
uv sync --locked
uv run python inference.py
uv run python inference.py --scenario data/scenarios/correction.json
uv run python -m benchmarks.stage1 --output runs/stage1-report.json
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

For the local browser demo:

```bash
uv run --extra ui --extra models --extra mlx python inference.py --ui
```

Open **http://127.0.0.1:8765**. Choose **CPU**, **CUDA** or **MLX** separately for
ASR, LLM and TTS, then click **Start session**. No API key, external ASR worker,
asset-preparation command or generated YAML is needed for this local demo.
The default models are **Whisper tiny.en**, **Qwen2.5-0.5B-Instruct** and public
**Pocket/Alba**. Downloads happen only after **Start** or **Download / prepare**;
progress and errors appear on the page. Unavailable devices are disabled.

For native streaming ASR on Linux, select **Nemotron 0.6B → CUDA**,
**Liquid LFM3 1.7B → CUDA**, and **Pocket → CPU** on the same page. Nemotron
processes new audio in 80 ms encoder chunks and emits complete decoded words.
The chunk duration is not a guarantee of 80 ms word or response latency.
These two choices currently support CPU/CUDA; their MLX selection is disabled.
LFM3 loads through native Transformers with thinking disabled and reasoning
tokens excluded from speech. The exact checkpoint is `LiquidAI/LFM3-1.7B`.

CPU and CUDA reuse the same pinned HF checkpoints. MLX runs on Apple Silicon
with native MLX adapters; its converted speech checkpoints are cached separately,
while Qwen reuses the same HF snapshot. The platform-marked `mlx` extra is a no-op
on Linux. Preferences stay in the browser; model files use the HF cache and
ignored `assets/runtime/` receipts. Cached models work without another download.

Whisper recognizes bounded phrases after a pause, rather than emitting Kyutai's
live word stream or semantic VAD. The UI labels that distinction, which matters
for latency comparisons. The original Rust/Candle ASR setup remains available
through explicit advanced YAML profiles below; existing macOS profiles are kept.
MLX adapters require physical Mac validation; Pocket CUDA/MLX are experimental.

**Check microphone** tests local levels without uploading audio. Select
**30-second test** for automatic session shutdown. **Scripted mock scenario**
still tests streaming/cancellation with clearly labelled tones and no downloads.
See [the UI guide](ui/README.md) for cache behavior and advanced profiles.

The default **CLI** profile downloads **no model weights**. Its ASR emits explicitly
scripted fixture events, its LLM emits fixture text, and its TTS produces tones.
File/scenario inference uses a real-time playback simulator. It writes traces
but does not send audio to your speakers. These runs test orchestration, not
recognition accuracy, speech quality, or real-model latency.

## Repository layout

```text
core/
  asr/                 Nemotron streaming, Whisper Torch/MLX, Kyutai Rust/Candle, mock
  llm/                 frozen Hugging Face/PyTorch and MLX streaming LLMs, mock
  tts/                 frozen Pocket Torch/MLX streaming and mock
  policy/
    actions.py         deterministic orchestration decisions
    rules.py           rule-based floor, generation, and emission orchestration
    phrases.py         phrase commitment boundaries
    features.py        named causal observations for current/future policies
  utils/
    audio.py           persistent resampling and frame aggregation
    assets.py          asset hash and identity verification
    workers.py         bounded synchronous model workers and cancellation
    trace.py           JSONL events and chunked causal feature tensors
    replay.py          real-time file and fixture input
  acoustic.py          fast energy/VAD features and frozen stereo VAP export
  config.py            strict typed YAML overlays and dotted CLI overrides
  interfaces.py        provider capabilities and session-owned contracts
  registry.py          explicit provider construction
  state.py             conversation, draft, segment, and playback state
  duplex.py            single-writer event reducer and asynchronous workers
  playback.py          bounded, cancellable simulated playback
  live.py              local full-duplex PortAudio microphone/playback harness
ui/                    local FastAPI/WebSocket server and buildless browser UI
  static/              page, styles, streaming capture/playback audio worklets
  tests/               dependency-free JavaScript audio tests
script/                asset preparation, specialist smoke tests, VAP export
benchmarks/            Stage 1 scenario runner and trace summaries
configs/               mock, local real-model, CPU/macOS, browser, and VAP profiles
data/scenarios/        synthetic activity/ASR-arrival fixtures
assets/                ignored local assets and manifests
tests/                 configuration, protocol, timing, cancellation invariants
docs/                  design guides and dated implementation log
inference.py           main inference entrypoint
train.py               Stage 2 controller training entrypoint
AGENTS.md              development conventions and invariants
pyproject.toml         uv package and optional model/audio dependencies
uv.lock                resolved dependency lock
```

## Configuration

Repeat `--config` to apply overlays in order; use `--set dotted.key=value` for
final overrides. Paths resolve relative to the working directory. Unknown keys,
incompatible frame sizes, unsupported live flush, and invalid buffer limits fail
validation. Config values are tuning hypotheses, not measured guarantees.

```bash
uv run python inference.py --config configs/mock.yaml \
  --set buffers.audio_max_ms=160 --check-config
```

`docs/local-kyutai.example.yaml` remains the original design example. Native
inference uses `transport.type=local`; `--ui` supplies the browser WebSocket
playback adapter. `configs/browser.yaml` declares its loopback host/port and AEC
profile. No model provider is silently substituted. The energy acoustic profile
is explicit; add `configs/vap.yaml` only
after preparing the VAP checkpoint.

## Advanced real specialist setup: Kyutai Rust/Candle

The one-command UI above prepares its own local models. The following explicit
profiles are for research runs using the original Kyutai semantic-VAD worker;
they are not prerequisites for the local UI model picker.

Install the optional Hugging Face, PyTorch, Pocket, and PortAudio bindings:

```bash
uv sync --locked --extra models --extra audio
```

The lock resolves optional packages too, but the default install does not install
PyTorch/CUDA. The PyPI Linux torch build can include substantial CUDA packages;
use PyTorch's documented installation/source configuration when preparing a
CPU-only environment and regenerate its lock intentionally. CUDA must match the
host. PortAudio and an accessible audio device are needed for microphone mode.

The model profile uses `LiquidAI/LFM3-1.7B` with its chat template. Custom code is
enabled only in `configs/local.yaml`; review the pinned model code before use.
CPU inference is an explicit `configs/cpu.yaml` overlay; no automatic offload or
quantization occurs. ASR plus BF16 LLM co-residency is not guaranteed on an 8 GB GPU.
On macOS use `configs/macos.yaml` for the explicit float32 LLM/CPU specialist
baseline and start the external Kyutai worker with `--cpu`. The adapter's ASR
device field is descriptive and does not switch a remote worker. The current
model lock targets Apple Silicon on macOS 14+; Intel macOS real-model installs
need a separately resolved compatible environment. The mock/browser demo has no
PyTorch dependency. MPS availability is checked if explicitly requested, and
unsupported kernels still fail; availability alone does not validate a model.

For Linux NVIDIA GPUs, use the [Linux CUDA setup](ui/README.md#linux--nvidia-cuda).
`configs/linux-cuda.yaml` selects CUDA ASR/LLM with automatic native BF16-or-FP16
LLM precision and CPU TTS/acoustics to reduce GPU contention. Append
`configs/linux-cuda-tts.yaml` to try experimental CUDA Pocket TTS too. The existing
macOS profiles and model defaults are unchanged; the separate
`configs/demo-linux-cuda.yaml` explicitly selects the same small Qwen model as the
working Mac demo, with SDPA attention for that model.

Check the installed runtime and selected devices before downloading/loading weights:

```bash
uv run --extra models python -m script.check_hardware \
  --config configs/local.yaml --config configs/linux-cuda.yaml \
  --require-cuda --probe-tensors
```

The check reports visible GPUs, precision support and optional real CUDA tensor
operations. It never treats local PyTorch CUDA availability as proof that the
external ASR worker uses CUDA. An unavailable requested device fails explicitly.

### 1. Prepare Pocket and immutable model assets

These explicit commands may download model weights. Hugging Face authentication
and any model/voice terms must be handled in your environment.

```bash
uv run --extra models python -m script.prepare_pocket
uv run python -m script.prepare_assets \
  --config configs/local.yaml --config configs/resolved-pocket.yaml \
  --download --local assets/pocket
```

The second command resolves the ASR Candle repository and LLM to immutable HF
commits, hashes downloaded files, and writes `assets/manifest.json` plus
`configs/resolved-assets.yaml`. Pocket preparation creates a local config with
local weight/tokenizer paths and an exported voice state. Include additional
worker TOML, Cargo.lock, or VAP files with repeated `--local` arguments and record
source commits with `--code-ref NAME=<40-character-SHA>`. Metadata-only preparation
without `--download` does not make a model available offline.

All generated `configs/resolved*` files and weights are ignored by Git. Tokens
are read from environment variables and never serialized into the app config.

### 2. Start the Kyutai worker

The Stage 1 guide selects **Rust/Candle ASR** for semantic VAD. This project's ASR
adapter is Python; there is no claim that the PyTorch STT implementation exposes
the same semantic-VAD capabilities. No recognizer is silently replaced.

Build `moshi-server` from an immutable upstream DSM Git revision using a suitable
Rust/CUDA toolchain. Start from that revision's
`configs/config-stt-en_fr-hf.toml`: set `batch_size=1`, review auth/logging, and
point the model, tokenizer, and Mimi entries at the pinned Candle files. The
application YAML is **not** an upstream server TOML.

For the macOS CPU build and worker flags, see the [macOS instructions](ui/README.md#macos--macbook-apple-silicon).

```bash
moshi-server worker --config /absolute/path/to/reviewed-worker.toml
export KYUTAI_API_KEY=your-local-worker-token
```

Alternatively, the adapter can own the worker process using an app overlay:

```yaml
models:
  asr:
    worker:
      command: [moshi-server, worker, --config, /absolute/path/to/reviewed-worker.toml]
```

Startup retries until the worker deadline and shuts down an owned process on
exit. An unexpected disconnect fails the session. Reconnect with a **new session**
rather than pretending the previous ASR state or sample clock survived.

### 3. Run smoke tests and inference

```bash
uv run --extra models python -m script.smoke llm \
  --config configs/local.yaml --config configs/resolved-pocket.yaml \
  --config configs/resolved-assets.yaml
uv run --extra models python -m script.smoke tts \
  --config configs/local.yaml --config configs/resolved-pocket.yaml \
  --config configs/resolved-assets.yaml --output runs/tts-smoke.wav
uv run python -m script.smoke asr --file data/private/example.wav \
  --config configs/local.yaml --config configs/resolved-pocket.yaml \
  --config configs/resolved-assets.yaml
uv run --extra models python inference.py --file data/private/example.wav \
  --config configs/local.yaml --config configs/resolved-pocket.yaml \
  --config configs/resolved-assets.yaml
uv run --extra models --extra audio python inference.py --mic \
  --config configs/local.yaml --config configs/resolved-pocket.yaml \
  --config configs/resolved-assets.yaml
```

Use `--cancel-after SECONDS` for LLM/TTS cancellation smoke tests. LLM and TTS
load once, remain frozen, and run outside the event loop. The text model cancels
and reconstructs its prompt; this baseline does not attempt hybrid-cache rollback.

Use **headphones** for native microphone mode: this path has no acoustic echo
cancellation. Capture resamples from the input device's native rate; output
requires PortAudio support for 24 kHz. Playback ACKs estimate the DAC end using
PortAudio timing; they are not physical-loopback or human-perception measurements.
`Ctrl+C` stops capture and playback. For browser capture with best-effort browser
AEC, use `--ui` and the profiles in [ui/README.md](ui/README.md).

### Optional stereo VAP

Install a reviewed, pinned upstream `vap` package and its documented dependencies
in a separate export environment. Use a complete matching VAP+CPC state dict:

```bash
uv run --extra models python -m script.export_vap \
  --checkpoint /path/to/full-vap-state.pt --source-revision <upstream-commit>
```

The export compares eager and TorchScript outputs on ordinary, silent, and
channel-swapped input. The adapter consumes `[1,2,40000]` for the default 2.5-second
context and expects `p_now`, `p_future`, and `vad` speaker probabilities. Regenerate
the export if changing context length. Add `configs/vap.yaml`, regenerate the
asset manifest, and run `script.smoke acoustic`. Published VAP variants with a
different architecture/checkpoint need a matching exporter; they are not assumed
interchangeable. Until then, the explicit energy/VAD baseline remains usable.

## Runtime and trace contract

- Capture is continuous during assistant output. Four 480-sample capture packets
  form each 1,920-sample Kyutai frame; the acoustic branch separately resamples to
  16 kHz. Overload stops with a logged fault rather than silently dropping audio.
- The policy runs every 80 ms. ASR arrival, LLM decoding, and synthesis are
  asynchronous. Transcript/feature availability is never backdated to word time.
- Meaningful partial text can trigger a draft. An emission gate releases small
  complete-word phrases with punctuation preferred. Draft/spoken-duration limits
  apply backpressure; token lead uses a conservative byte proxy in this baseline,
  rather than claiming tokenizer-exact scheduling. Pocket gets a complete phrase
  per call and streams audio output; it does not incrementally accept text.
- Fast acoustic onset pauses playback while recognition continues. The heuristic
  resumes on a short acknowledgement or yields/revises on a correction or sustained
  takeover. This is a deterministic baseline, not learned intent classification.
- Generation IDs protect LLM, TTS, and playback boundaries. Flush removes queued
  output; an already-rendering packet cannot be recalled and is logged separately.
  Complete played segments enter history. Partial unaligned speech uses an explicit
  `[interrupted]` marker instead of guessed words. Drafts execute no tools.
- Live ASR flush is disabled and rejected if enabled. EOF-only drain uses tracked
  virtual padding/markers and cannot resume as a live stream. EndWord closes a
  word, not a user turn. Semantic VAD horizons are features, not fixed wait timers.

Each `runs/<timestamp-id>/` contains `config.json`, `environment.json`, JSONL events,
a named/hash-versioned feature schema, compressed feature chunks, and an asset
manifest when supplied. Features are raw Stage 1 telemetry with availability
flags. Stage 2 records a separate hashed schema and optional frozen text embeddings;
normalization is fit on the training split only. Audio is
not retained by inference. Traces contain text, so keep them private as appropriate.

```bash
uv run python -m benchmarks.stage1 --trace runs/<timestamp-id> \
  --output runs/real-runtime-summary.json
```

The summary reports capture continuity, p50/p95 timings, starvation/fault counts,
and process peak RSS. GPU allocation is recorded when a real HF CUDA backend runs.
The supplied scenario suite covers ordinary response, hesitation, acknowledgement,
and correction. Tests additionally inject cancellation, stale output, queue
overload, and reconnect conditions. Full-Duplex-Bench, real-dialogue policy training,
and deployment promotion gates are later-stage work.

## Status and sources

Mock runtime tests and benchmarks are recorded in
[the implementation log](docs/implementation-log.md). Real-model downloads,
GPU co-residency, VAP checkpoint export, live microphone behavior, recognition
quality, and physical stop latency still require checks on the target hardware.
The original Stage 1 guide's real-hardware acceptance boxes remain unchecked.

Implementation API references:

- [Stage 1 specification](docs/Stage_01_Specialist_Models_and_Runtime.md)
- [Kyutai microphone protocol](https://github.com/kyutai-labs/delayed-streams-modeling/blob/main/scripts/stt_from_mic_rust_server.py)
- [Kyutai EOF/file protocol](https://github.com/kyutai-labs/delayed-streams-modeling/blob/main/scripts/stt_from_file_rust_server.py)
- [LFM3 model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- [Pocket TTS API](https://github.com/kyutai-labs/pocket-tts)
- [VAP model interface](https://github.com/ErikEkstedt/VoiceActivityProjection)
