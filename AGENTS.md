# Repository instructions

## Scope and layout

- Implement only the user-authorized stage. The four guides in `docs/` are a
  backlog, not evidence that a feature or benchmark already exists.
- Specialist code belongs in `core/asr`, `core/llm`, and `core/tts`. Decisions,
  orchestration rules, phrase commitment, and policy observations belong in
  `core/policy`. Shared audio, asset, trace, replay, and worker helpers belong in
  `core/utils`. Keep common runtime state and the duplex engine directly in `core`.
- The local browser test harness lives in `ui/`. It uses streaming and deterministic
  rules to measure the specialist flow before training. Keep mock tones visibly
  labelled; use the configured real providers for microphone recognition.
- The default `inference.py --ui` uses explicit per-component model/device choices,
  first-use downloads and a device-independent HF file cache. Keep generated asset
  receipts internal; never require hand-created resolved YAML for that flow.
  Local Whisper is phrase buffered and lacks Kyutai semantic VAD/alignment; label
  that difference. MLX means native MLX, never an alias for PyTorch MPS. Preserve
  the advanced Rust/Candle profiles and their stricter manifest checks.
- Native Nemotron uses the verified Transformers streaming interfaces, persistent
  resampling/STFT overlap and bounded encoder/LSTM state. Gate speech commitment
  on observed ASR progress and final-word completion; audio chunk duration is not
  word latency. Do not invent alignment or semantic VAD. Keep LFM3 reasoning
  internal and preserve the full hybrid cache reset on a new request.
- Put training/preparation helpers in `script/`; keep `inference.py` and `train.py`
  as repository-root entrypoints. Use `configs/`, `data/`, and `benchmarks/` for
  their respective artifacts. Stage 1 has no model or policy training.
- Use Python 3.12 and uv. Maintain `pyproject.toml` and `uv.lock` together.
- Stage 2 controller code stays in `core/policy`, training/data helpers in
  `script/policy`. Rules remain the default. Keep synthetic algorithm smoke
  results distinct from licensed/consented conversation validation.
- Keep one conditional-mask implementation for collection and training. Record
  no-ops, forced acoustic interventions and missing features explicitly. WL uses
  still-speaking paths; RL regenerates action-dependent runtime state and samples
  only training-split scenarios. Never refit normalization on validation/test.

## Runtime contracts

- Keep ASR listening throughout playback. Never silently discard captured audio.
- The event reducer owns mutable conversation state; model workers publish events.
- Tag all speculative work and PCM with a generation ID. Reject stale output at
  the playback boundary. Only confirmed complete played segments enter history;
  use an explicit interruption marker when word alignment is unavailable.
- Keep draft/commit/played state separate, bounded queues and caches, and priority
  emergency stop. Never execute side effects while drafting.
- Store interruptions as structured history metadata, never assistant dialogue.
  Reserved runtime markers must not enter LLM prompts or TTS text. Acoustic
  takeover without fresh ASR cancels/waits; it must not regenerate the old query.
  Keep late played receipts ordered with their generation before newer user turns.
- Return browser audio credits on validated worklet consumption, separately from
  delayed output confirmation. Consumption must never commit played history or
  complete a response; track output still awaiting confirmation and reject stale
  generation receipts. Keep both packet collections bounded.
- Preserve capture/sample indices and separate observation availability times.
  Future annotations may label examples but may not become policy observations.
- Unsupported capabilities must fail explicitly. Never silently change models,
  devices, language profiles, or invent ASR confidence/alignment. Live flush stays
  disabled until verified on a pinned backend.
- Keep specialists frozen. Preserve inference-mode/thread teardown and session
  isolation. No attention-only rollback of hybrid-model caches.

## Validation and documentation

- Run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run pytest`.
- For UI changes, run `uv run --extra ui pytest` and
  `node --test --test-isolation=none ui/tests/audio.test.js`. Exercise browser
  playback and cleanup; report physical microphone/model checks separately.
- Exercise mock inference and the Stage 1 benchmark after runtime changes.
- Keep real-model smoke tests explicit; never describe mock tones as speech
  quality measurements or mark hardware acceptance gates passed without evidence.
- Do not commit weights, credentials, raw recordings, caches, or run outputs.
- Append dated entries with title, rationale, changes, checks and limitations to
  `docs/implementation-log.md`, using Asia/Colombo timestamps.
