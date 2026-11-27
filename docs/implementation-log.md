# Implementation log

Entries use Asia/Colombo time (UTC+05:30). Design documents describe acceptance
requirements; an implementation entry does not by itself mark those gates passed.

## 2026-11-27 17:14:58 +05:30 — Stage 1: frozen specialist runtime and uv foundation

### Summary

Implemented the Stage 1 Python project, specialist adapters, deterministic duplex
orchestration, replay fixtures, local microphone/playback harness, and verification
tools. Used the requested `core/`, `script/`, root-entrypoint, configuration, data,
and benchmark layout. Specialist/policy training remains outside this change.

### What was built and why

- **Project foundation:** `pyproject.toml`, Python 3.12 selection, `uv.lock`, package
  boundaries, Git exclusions, `README.md`, and standard `AGENTS.md`. Optional
  `models` and `audio` extras keep mock development independent of model weights,
  CUDA packages, and microphone hardware. The lock resolves 86 packages including
  optional dependencies; the lightweight development environment was installed.
- **Configuration and provenance:** strict nested Pydantic settings, ordered YAML
  overlays, dotted CLI overrides, provider construction, immutable HF revision
  resolution, SHA-256 manifests, and startup checks. Asset preparation is explicit
  so imports/infrastructure tests do not download large weights. Pocket preparation
  exports a local voice state and replaces remote weight/tokenizer references with
  local paths; transitive files are included in the manifest.
- **ASR (`core/asr`):** a Python MessagePack/WebSocket adapter for the guide's Kyutai
  Rust/Candle backend, optional owned-worker startup/teardown, 24 kHz framing,
  Word/EndWord normalization, semantic VAD validity, marker handling, EOF-only tail
  drain, and a scripted mock. Every capture sample is preserved through framing;
  the nominal transcript delay is not subtracted a second time. Unsupported live
  flush is rejected. Disconnect requires a fresh session rather than assumed state
  continuity. The Rust/Candle selection preserves the guide's semantic-VAD path;
  no equivalent PyTorch-ASR capability is claimed.
- **LLM (`core/llm`):** frozen Hugging Face/PyTorch loading with the tokenizer's chat
  template, bounded streaming, context checks, cooperative stopping, and a mock.
  Cancellation/re-prefill avoids unsupported rollback of LFM hybrid caches.
- **TTS (`core/tts`):** frozen Pocket/PyTorch phrase-to-audio streaming, isolated
  voice state, producer cancellation, and explicit tone-only mock output. A phrase
  is supplied as complete text; audio-output streaming is not described as
  incremental text-input streaming.
- **Acoustic processing:** persistent resamplers, fast CPU energy/activity/overlap
  features, bounded user/actually-played stereo history, and an optional frozen
  TorchScript VAP adapter. A separate export helper checks matching upstream VAP
  outputs against ordinary, silent, and channel-swapped inputs. No VAP weights were
  available or exported in this session; the explicit energy baseline works alone.
- **Duplex engine (`core/duplex.py`):** a single-writer event reducer, independent
  capture/ASR/LLM/TTS/playback tasks, an 80 ms heuristic policy, transcript/context
  revisions, unique generation IDs, draft/commit/played states, phrase boundaries,
  bounded queues, and backpressure. Fast onset pauses output; later available text
  informs resume versus yield/revise. A high-priority emergency-stop request
  overrides queued policy work. Drafting has no tool-execution path.
- **Playback correctness:** generation checks at enqueue, queue flush on
  invalidation, explicit handling of a render-in-flight packet, complete played
  segments in history, and an interruption marker for unaligned partial speech.
  Queued audio remains cancellable; device-rendered audio cannot be recalled.
- **Inference and local I/O:** root `inference.py` supports paced synthetic replay,
  real-file input, configuration inspection, and a native PortAudio full-duplex
  harness. Capture resamples from the device rate outside the callback. Playback
  uses 24 kHz packets and estimated DAC-end acknowledgements. This native path has
  no AEC and requires headphones; the Stage 3 browser UI was not implemented.
- **Trace and benchmark handoff:** resolved configuration/environment snapshots,
  versioned JSONL events, named/hash-versioned raw feature chunks, resource records,
  synthetic scenarios, specialist smoke commands, and p50/p95 trace summaries.
  Feature age and missingness are explicit. Stage 2 semantic embeddings and feature
  normalization have not been trained. Inference does not retain raw audio.
- **Training boundary:** root `train.py` delegates to `script/train.py`, which
  explains that Stage 1 has no training objective and exits with status 2. No SFT,
  Window Likelihood, RL, or advanced-stage code was added.

### Validation performed

| Check | Result |
|---|---|
| `uv lock --check --offline` with the prepared cache | Passed; lock resolves 86 packages |
| `ruff check .` | Passed |
| `ruff format --check .` | Passed; 47 Python files formatted |
| Python compilation of packages and root entrypoints | Passed |
| `pytest -q` | **29 passed in 3.58 seconds** |
| Root inference with the basic mock fixture | Produced played `Four.` history and versioned traces |
| Configuration and preparation/smoke CLI inspection | Passed |
| Root training entrypoint | Correctly declined Stage 1 training |
| Four-scenario final mock benchmark | Completed; zero capture gaps and zero runtime faults |

Tests cover nested configuration errors, the original example schema, asset
tampering, persistent resampling, capture aggregation, ASR protocol normalization,
arrival-time causality, instruction/acknowledgement heuristics, playback history,
stale PCM, partial/render-in-flight cancellation, bounded queues, worker stopping,
cancel-before-start, unique response generation IDs, and new-session reconnect.

The final benchmark report is the ignored local artifact `runs/stage1-report.json`:

| Synthetic scenario | Captured samples | Capture gaps | Runtime faults | Policy compute p95 |
|---|---:|---:|---:|---:|
| Backchannel | 115,200 | 0 | 0 | 0.298 ms |
| Basic | 57,600 | 0 | 0 | 0.151 ms |
| Correction | 115,200 | 0 | 0 | 0.376 ms |
| Hesitation | 67,200 | 0 | 0 | 0.315 ms |

The correction scenario rejected one late stale PCM packet. These figures measure
this synthetic heuristic/runtime run, not speech quality, GPU performance,
statistically established latency, or Full-Duplex-Bench results.

Dependency resolution initially failed because the filesystem sandbox denied DNS;
the reviewed network-enabled commands generated the lock and installed development
dependencies. The sandbox also stalled asyncio executor shutdown. A minimal
reproduction exited normally outside that sandbox, so final async tests and
benchmarks ran through the reviewed execution path. No application workaround for
that environment-specific restriction was introduced.

### Remaining real-hardware acceptance gates

- No real ASR/LLM/TTS weights were downloaded or executed. The NVIDIA driver was
  unavailable (`nvidia-smi` could not communicate with it). Model-specific load,
  throughput, WER, resource contention, cancellation, and language tests remain
  required on the target machine.
- A pinned Rust worker build/TOML and matching actual running artifacts must be
  prepared and verified. Manifest code refs record provenance; a remote worker's
  revision is not inferred from its WebSocket messages.
- Published VAP variants need a matching complete checkpoint/export environment.
  Real VAP timing and channel behavior remain unmeasured.
- The native microphone harness has not been exercised against an audio device.
  Device support for 24 kHz output, echo behavior, reference-channel alignment,
  physical stop latency, and seams between short synthesized phrases require
  listening/loopback tests. DAC acknowledgements are estimates.
- Heuristic acknowledgements and conservative byte/spoken-duration lead estimates
  are a baseline. They do not establish learned conversational intent or exact
  tokenizer-level speculative suspension. Bounded decoder queues can hold a small
  amount of generated text ahead of the engine's draft buffer.
- Live ASR flush remains disabled pending a validated causal backend path. No
  side-effectful tools, browser server, training corpus, learned controller, or
  deployment promotion are included.

The original Stage 1 acceptance checkboxes were left unchanged because their
real-model and live-hardware requirements have not all been demonstrated.

## 2026-11-27 18:56:50 +05:30 — Policy/utilities refactor and streaming browser lab

### Summary

Reorganized the Stage 1 code and added the requested local browser demo before
Stage 2. The demo exercises streaming and deterministic rule-based orchestration
through the existing ASR → LLM → TTS engine. No trainable conversational policy,
human-dialogue training, RL objective or checkpoint loading was introduced.

### What changed and why

- Created `core/policy/` alongside `asr/`, `llm/` and `tts/`. Moved the decision
  contract into `actions.py`, deterministic orchestration into `rules.py`, phrase
  commitment into `phrases.py`, and the causal observation schema/vector into
  `features.py`. Named the implementation `RuleBasedOrchestrator` to make its
  current behavior explicit. Common runtime state, model interfaces, playback and
  the duplex engine remain directly in `core/`.
- Created `core/utils/` and moved audio framing/resampling, asset verification,
  bounded worker bridging, trace storage and replay utilities into it. Updated
  specialist, script, benchmark, inference and test imports. Old module files were
  removed rather than retaining two implementations. Updated README and agent
  instructions to document the new ownership boundaries.
- Created the `ui/` package with a buildless HTML/CSS/JavaScript page, FastAPI
  server, WebSocket protocol, playback adapter and bounded timing summaries.
  Added the optional `ui` uv extra and updated the dependency lock. Root inference
  now accepts `--ui`; `configs/browser.yaml` supplies loopback/browser settings.
  The native CLI and browser use the same engine and specialist registry.
- Added browser microphone capture and playback AudioWorklets. Capture continues
  during output; the server persistently resamples the negotiated device rate to
  24 kHz. Output is resampled continuously for the AudioContext rate, with bounded
  playback queues and generation checks. PCM packets have explicit float32
  little-endian encoding, sequence IDs and sample counters.
- Browser playback now releases server audio credits only after ordered ACKs of
  transmitted packets. Priority pause/resume/flush messages clear stale output;
  flush confirmation follows outstanding render ACKs. The engine reconciles old
  partial segments after browser flush confirmation, preserving complete played
  phrases or an explicit interruption marker. Server/client checks reject stale
  packets, forged identifiers, duplicate/out-of-order ACKs and capture gaps.
- Added a manual output-interrupt command that invalidates the response while
  retaining the session and capture. Stop/disconnect closes the session and audio
  resources. The server admits one session, rejects cross-origin browser socket
  requests, enforces loopback serving and detects missing playback ACKs.
- Added trace observation without a second runtime, plus an explicit first-TTS-PCM
  event. The UI shows ASR partials, streamed drafts, confirmed played text, rule
  decisions, generation IDs, queue depth, recent audio energy and timing summaries.
  A silence slider affects both endpoint paths for the demo. Session summaries
  can be downloaded; full versioned traces remain under `runs/`.
- Clearly separated all-mock, mixed and real model profiles. Mock mode plays tones
  and scripted transcript arrivals; it disables fake microphone recognition.
  Real microphone mode uses the configured specialists and requests best-effort
  browser AEC. Model errors remain visible instead of causing silent fallback.
- Added `ui/README.md` with launch commands, real-model setup, protocol boundaries
  and precise timing definitions. Previous entries' statements about deferring
  the browser harness describe the earlier implementation; this user-requested
  follow-up adds that harness before training, without implementing Stage 2.

### Validation

| Check | Result |
|---|---|
| Python test suite, including HTTP/WebSocket integration | **37 passed in 6.96 s** |
| JavaScript PCM/resampler/capture/playback tests | **4 passed** |
| Ruff lint and formatting | Passed; 60 Python files formatted |
| Python compilation, JavaScript syntax, offline lock check | Passed |
| CLI mock inference after refactor | Played `Four.` and wrote versioned traces |
| Four existing Stage 1 mock benchmarks | All completed; zero capture gaps and zero runtime faults |
| Actual browser/worklet basic, backchannel, correction and hesitation scenarios | All completed; confirmed expected played text and timing output |
| Browser silence control | 960 ms setting respected; observed 1,169 ms playback ACK interval in that run |
| Browser manual interrupt and Stop | Passed; interrupt retained session, Stop released it |
| Browser page reload and fresh reconnect | Passed; no stale session blocked the next run |
| Desktop and 390 px mobile layout | Inspected screenshots; no horizontal overflow |
| Browser JavaScript errors during scenario/control QA | None observed |

The Python suite includes eight new UI tests for assets/metadata, full WebSocket
mock flow, reconnect, PCM bounds, microphone resampling/continuity, ACK ordering,
priority flush, timing separation, real-ASR requirements and cross-origin checks.
There was one upstream Starlette TestClient deprecation warning about httpx; no
test failed. Node audio tests were run without child-process isolation because
the execution sandbox otherwise did not expose individual test results.

Browser QA used temporary headless Chromium outside the filesystem/network
sandbox against an owned loopback server. Screenshots were inspected at desktop
and mobile widths. The temporary server was stopped after verification. No Site
was registered or published; the Sites skill's local-repository guidance was
used for implementation and preview.

### Measurement limits and remaining checks

- Browser playback ACK measures a client rendering estimate plus the return
  network trip. It does not prove physical speaker or human-perception latency.
  ASR first-partial timing includes silence before the first user speech. Mock
  timings are infrastructure tests, not speech quality/model benchmark results.
- Real ASR/LLM/TTS weights and physical microphone/speaker hardware were not run
  in this change. The real-profile path still requires the prepared immutable
  assets, a matching running Kyutai worker and working model hardware. Existing
  real-model accuracy, GPU contention, VAP alignment and physical stop-latency
  acceptance gates remain pending.
- Browser AEC is requested rather than guaranteed. JSON/base64 transport is
  intentionally limited to the local single-user test harness. Production
  networking, deployment and trained conversational behavior remain later work.
- Existing real-run asset manifests must be regenerated after the lockfile change.
