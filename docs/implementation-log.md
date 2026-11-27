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

## 2026-11-28 00:18 +05:30 (Asia/Colombo) — Microphone diagnostics and macOS setup

### Rationale

The default browser launch selected mock ASR, so its disabled microphone option
provided no way to check a real input device and little explanation of the
required model setup. The real-model profile also selected CUDA, unsuitable for
a MacBook. This follow-up remains within the Stage 1 browser/specialist harness.

### Changes

- Added **Check microphone** with device selection, actual captured input levels,
  device name and AudioContext sample rate. It works in the mock demo without
  opening a WebSocket/model session, uploading audio, or inventing transcription.
  Live microphone selection now explains the real-ASR requirement and links to
  preparation steps and an OS-specific launch command.
- Requested microphone permission and resumed audio directly from the user
  gesture. Added actionable permission/device errors, including the macOS privacy
  settings path. Stop/disconnect releases tracks, worklet ports, nodes and the
  audio context. An audio-attempt counter rejects callbacks from old sessions
  and releases late streams when Stop occurs during a permission request.
- Displayed detected server OS/version/architecture and browser OS separately.
  Metadata now includes configured specialist devices and explains that the ASR
  device belongs to the external worker. Detection recommends configuration
  without silently selecting a model or device. The status/setup routes load no
  weights and expose no credentials.
- Added `configs/macos.yaml`: explicit CPU ASR-worker metadata, CPU acoustic/TTS,
  and float32 CPU LLM, retaining all configured model identities. Added explicit
  MPS availability checks alongside the existing CUDA guard; neither falls back.
- Documented Apple Silicon launch/preparation, CPU-only Rust worker build and
  `--cpu` invocation, microphone permissions, native versus browser audio
  dependencies, Intel/current-lock limitations and real-model smoke commands.
  `pyproject.toml` and `uv.lock` required no changes: existing extras already
  resolve on the Apple Silicon host.

### Checks

| Check | Result |
|---|---|
| `uv run ruff check .` | Passed |
| `uv run ruff format --check .` | Passed; 62 Python files |
| `uv run pytest` | 46 passed |
| `uv run --extra ui pytest` | 46 passed |
| `node --test --test-isolation=none ui/tests/audio.test.js` | 6 passed |
| Mock CLI inference | Completed; confirmed `Four.` |
| Four Stage 1 mock benchmarks | Completed; zero capture gaps/overloads/faults |
| Locked UI/model install dry run on Darwin arm64 | Resolved existing extras; no weights downloaded |
| Actual Brave/Chromium worklets: local input check | Synthetic input meter/device discovery worked; no WebSocket opened |
| Stop during pending permission, late grant and denied permission | Tracks/context released; macOS guidance displayed |
| Browser scripted playback and cleanup | Confirmed played text and closed audio context |
| Browser microphone → Kyutai adapter → mock LLM/TTS | Transcript/draft/playback ACKs, 65 continuous input frames and output interrupt passed |
| Microphone session Stop, reload, fresh reconnect | Passed; tracks/context released and server session cleared |
| Desktop and 390 px layout | Screenshots inspected; no horizontal overflow |
| Browser JavaScript errors | None observed |

The synthetic Python integration test sends 48 kHz microphone packets through the
browser protocol, persistent resampler and real Kyutai adapter to a fake
MessagePack socket while mock output plays. New tests cover profile preservation,
unavailable-device failures, host detection, input constraints and permission
guidance. Both full Python runs reported the existing upstream Starlette/httpx
deprecation warning. The microphone integration test was additionally rerun after
adding simulated render delay, and passed.

Browser QA ran temporary Playwright scripts with the installed Brave browser on
Darwin arm64, synthetic microphone input and an owned loopback test server. The
full microphone flow used a synthetic Kyutai socket and clearly labelled mixed
mock language/tone specialists. Temporary QA scripts/screenshots stayed outside
the repository; traces/benchmark output remain ignored.

### Limitations

- Physical microphone/speaker behavior and real ASR/LLM/Pocket weights were not
  tested. The model install check was a dependency dry run. Speech accuracy,
  real-time performance, memory use and hardware acceptance gates remain pending.
- The current locked PyTorch macOS wheels target Apple Silicon/macOS 14+. Intel
  Macs can run the mock/browser harness; real models need a separately resolved
  compatible environment. Metal/MPS model kernel compatibility is not claimed.
- The external Rust worker must be built/configured for the intended device and
  matching pinned assets. Changing its descriptive app device field cannot
  reconfigure that process. Browser AEC remains best effort.
- Audio starts flowing into ASR after the server's ready message. Users should
  wait for the Listening status; the local check is not a transcription service.
  No model/policy training or production deployment was introduced.


## 2026-11-28 00:55 +05:30 (Asia/Colombo) — Real microphone trial and macOS runtime fixes

### Rationale

The user requested actual speech input/output in a 30-second online demo. The
running server on port 8765 still selected all three mock providers. No real
model packages, prepared assets or Kyutai worker were installed. This follow-up
prepared real specialists and exercised the physical MacBook Pro microphone,
not a scripted transcript or synthetic microphone device.

### Changes

- Installed the existing locked model/UI extras; `pyproject.toml` and `uv.lock`
  remain unchanged. Downloaded/pinned ASR, LFM3 and Pocket assets into an ignored
  local setup; built official `moshi-server` at
  `e6a55d2722a65870ef52a6c9f6ecfc0e90f38362`. The worker TOML topology came from
  DSM revision `4c4f65e147df056adf3346290d64c7b9649b18c9`.
- Added explicit `--config` and `--preset-only` Pocket preparation. The public
  preset-only checkpoint was selected for Alba because the default voice-cloning
  checkpoint was gated. Preparation/runtime reject upstream checkpoint
  substitution instead of adopting an undisclosed fallback.
- Fixed Pocket's real cache/thread failure: inference-mode tensors created in
  the outer producer cannot be mutated in Pocket's internal generation thread.
  Use `no_grad` for that adapter while retaining frozen/eval weights and the
  backend's no-grad thread behavior. LLM inference-mode handling is preserved.
  Added a real Torch tensor/thread regression test and voice-state isolation check.
- Fixed a real decoder/phrase deadlock: HF's leading-space chunks such as `I`,
  ` am` filled the word budget before the second word had a closing separator.
  The reducer now counts completed words for backpressure, allowing one bounded
  unfinished word. Phrase commitment accepts newline/other whitespace boundaries.
  An unfinishable word exhausting the byte budget fails explicitly. Added an
  end-to-end leading-space generation/playback regression test.
- Added explicit `enable_thinking` chat-template configuration and applied the
  configured CPU thread count in real LLM/TTS smoke tests. Kyutai protocol `Error`
  messages now raise a worker fault rather than becoming inert protocol events.
- Added `configs/macos-metal.yaml` for explicit ASR Metal + LLM MPS/FP16, retaining
  CPU Pocket/acoustics. The external worker uses `dtype_override = "f16"` and a
  Metal build without `--cpu`. No automatic device fallback was added.
- Added `configs/demo-macos.yaml`, explicitly selecting
  `Qwen/Qwen2.5-0.5B-Instruct` for a small real speech demo. LFM3 produced invalid,
  repetitive text in direct CPU/MPS smoke tests and is not claimed validated.
  The separate demo profile displays its actual Qwen identity in the UI. The
  existing LFM2.5 cache contained revision metadata only, not model weights.
- Added **Session limit → 30-second test**. The client timer starts after model
  readiness and stops/releases capture and playback. Until Stop is still offered.
  Updated setup instructions for public Pocket assets and the compact real demo.

### Real checks and observed limitations

The target was an Apple Silicon MacBook Pro with 16 GB RAM. GPU availability
checks inside the filesystem sandbox returned unavailable; explicit checks in
an approved host process confirmed MPS availability. Full-precision co-residency
caused severe memory pressure and no useful live ASR result in an early trial.
The explicit FP16 profile and smaller LLM avoided that condition.

| Check | Result |
|---|---|
| Real Pocket synthesis after thread fix | 67,200 samples generated; first PCM about 201 ms in the standalone test |
| Generated speech → real Kyutai Metal FP16 ASR | Actual words recognized; first word about 1,386 ms, total about 3,063 ms |
| Real compact LLM smoke | Correctly generated `The capital of Japan is Tokyo.` |
| 30-second browser timer | 29.98 seconds captured with continuous sample indices |
| Physical microphone, repaired engine, Safari live conversation | 44.78 seconds captured; 45 ASR word events; 14 confirmed played phrases |
| Capture during assistant playback in final run | 1,007 packets; ASR stayed connected |
| Final live capture gaps / runtime faults | Zero / zero |
| Final Stop | UI showed Session stopped, Microphone released, Inactive; server busy=false |
| `uv run ruff check .` / `uv run ruff format --check .` | Passed; 63 Python files |
| `uv run pytest` / `uv run --extra ui pytest` | 51 passed in each run |
| `node --test --test-isolation=none ui/tests/audio.test.js` | 6 passed |
| Mock CLI inference and four Stage 1 benchmarks after runtime fixes | Completed; zero capture gaps, overloads or runtime faults |

The initial 30-second real trial exposed the leading-space decoder stall: speech
was recognized but only `Yes, I` reached played history. The final successful
Safari run used **Until Stop**, so it lasted **44.78 seconds**, not exactly the
requested 30 seconds. It confirmed complete real responses, including
`I am built by Alibaba Cloud.`, plus expected interruption markers while the
user spoke over output. No raw microphone recording was saved. Private text
traces are ignored under `runs/`; the final trace is
`runs/20261128-005126-ee0321bc`.

Final-run timing summaries: ASR first partial 2,387 ms (including initial user
silence); LLM first-text p50/p95 183/1,009 ms; TTS first-PCM p50/p95 113/230 ms;
turn-to-playback-ACK p50/p95 1,145/2,342 ms. ACKs are browser render estimates
including return transit, not physical speaker-loopback measurements.

Speech flow is demonstrated, not a general quality acceptance result. The small
Qwen model hallucinated its model identity in one reply; the UI's configured
provider/model labels are authoritative. Background audio and interruptions
also affected recognition. LFM3 response quality, broader ASR accuracy, physical
stop latency, AEC quality and all other unmeasured Stage 1 gates remain pending.
Brave later displayed a blank page; the final working conversation used Safari.
The real demo was left running on loopback port 8768 with an idle local worker;
assets, manifests, credentials, build tools and run outputs were not committed.
