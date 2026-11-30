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


## 2026-11-28 12:56 +05:30 (Asia/Colombo) — Explicit Linux NVIDIA demo profiles and real CUDA checks

### Rationale

The user requested Linux NVIDIA support alongside the working macOS demo. Device
placement needs explicit profiles and real kernel/model checks: a CUDA label on
an external ASR connection does not establish where that worker executes. Keep
the existing Mac profiles and model choices while allowing a measured comparison
of CPU and CUDA TTS before choosing a shared-GPU configuration.

### Changes

- Added `configs/linux-cuda.yaml`: CUDA ASR worker setting, CUDA LLM with native
  BF16 or FP16 chosen by `dtype: auto`, a 2,048-token context, and CPU TTS/acoustics
  as the initial shared-GPU baseline. Added optional `linux-cuda-tts.yaml` for
  experimental Pocket CUDA. `cpu.yaml` now explicitly resets all specialist
  devices. Existing macOS overlays were preserved.
- Added `demo-linux-cuda.yaml`, explicitly selecting the same small Qwen model
  as the Mac demo, greedy decoding, 64 output tokens and PyTorch SDPA. This does
  not replace the original LFM3 profile. Attention selection is opt-in so other
  models retain their backend's default. Explicit unsupported devices/native
  BF16 requests fail rather than silently falling back.
- Added lazy, cached local accelerator reporting and `script.check_hardware`
  with optional synchronized CUDA tensor probes. The browser recommends the
  appropriate overlay, reports local CUDA availability and shows loaded LLM/TTS
  devices/precision. ASR remains labelled as an external worker setting, not
  verified placement. Contradictory owned ASR commands containing `--cpu` with
  an accelerator setting fail validation.
- Enabled Pocket CUDA weight placement before voice preparation, preserved
  original model precision and per-request voice-state isolation, and retained
  `no_grad` for its internal mutable-cache threads. Actual GPU synthesis exposed
  a pinned Pocket 1.1.1 behavior: exported voice caches are restored on CPU even
  when weights are on CUDA. Added explicit recursive cache-tensor transfer while
  preserving integer offsets and other metadata; CPU behavior is unchanged.
- Forward a producer stop event when the installed Pocket API supports it and
  avoid a redundant cache copy when supported. The locked release has no native
  producer cancellation; stale output filtering remains necessary. Pocket 1.1.1
  also drops CUDA indices in internal device properties, so nonzero logical GPU
  placement fails explicitly. Select a physical GPU with `CUDA_VISIBLE_DEVICES`
  and use logical `cuda:0`. The LLM supports other explicit visible indices.
- Added resolved runtime details to model-ready traces, per-device PyTorch VRAM
  counters including TTS-only placement, and audio duration/real-time factor to
  the TTS smoke output. Updated Linux setup, asset preparation and pinned CUDA
  worker build instructions. No new dependency resolution was required:
  `pyproject.toml` and `uv.lock` remain unchanged and pass the lock check.

### Checks and real measurements

Initial sandbox GPU checks could not access the driver. A host-process check
confirmed an NVIDIA GeForce RTX 4060, driver 595.104.02, compute capability 8.9,
and native BF16 support. Installed the existing locked UI/model extras, yielding
PyTorch 2.15.0+cu132 / CUDA 13.2. The hardware preflight passed real BF16 LLM and
FP32 TTS matrix operations on `cuda:0`; it correctly left ASR unverified.

Downloaded Qwen at revision `7ae557604adf67be50417f59c2c2f167def9a775` into
the ignored local HF cache and prepared separate public Pocket preset assets for
validation, preserving the earlier Mac asset files. Exercised the real adapters
twice each with frozen weights and a fixed seed. The Qwen prompt asked for
Japan's capital; both answers were `The capital of Japan is Tokyo.` Pocket used
the same short English test sentence and Alba preset on CPU and CUDA, with the
LLM resident but idle and no ASR process. Generated PCM was nonempty and finite.

| Final real-adapter check | First request | Second request (warm) |
|---|---:|---:|
| Qwen CUDA BF16/SDPA first text | 284 ms | 16 ms |
| Qwen complete response | 371 ms | 87 ms |
| Pocket CPU first PCM | 109 ms | 94 ms |
| Pocket CUDA first PCM | 179 ms | 31 ms |
| Pocket CPU generation time / audio duration | 0.255 | 0.232 |
| Pocket CUDA generation time / audio duration | 0.115 | 0.090 |

CPU outputs were 3.36 seconds; CUDA outputs were 3.12 seconds despite the same
seed, so this is a small feasibility comparison, not a controlled quality or
general speedup result. First-request timings exclude model loading. Peak
PyTorch allocation was approximately 1.41 GiB for this small-model test; it
excludes external ASR, driver allocations and other processes. Local reports
and generated WAVs are ignored under `runs/cuda-validation/`.

| Regression check | Result |
|---|---|
| `uv run ruff check .` / `uv run ruff format --check .` | Passed; 66 Python files |
| `uv lock --check --offline` | Passed |
| `uv run pytest` / `uv run --extra ui pytest` | 65 passed in each run, including a real CUDA cache-transfer test |
| `node --test --test-isolation=none ui/tests/audio.test.js` | 6 passed |
| Mock CLI inference and four Stage 1 benchmarks | Passed; zero capture gaps, overloads or runtime faults |
| Headless Chromium browser | CUDA detected/recommended correctly; mock scenario playback, restart and Stop passed; no page errors |

OS-only tests now isolate their hardware probe: mocking Linux's process-global
platform name to Darwin during a real Torch import poisoned Torch initialization
in an intermediate test run. That test-isolation issue was fixed before the
passing full suites. The suites emit an upstream Starlette/httpx deprecation
warning. The temporary browser validation server on port 8776 was shut down.

### Limitations

No CUDA-built external ASR worker or `nvcc` was available on this Linux host.
ASR GPU execution, full GPU-stack co-residency, a physical Linux microphone
conversation, speech quality and end-to-end p95 remain unverified. Hardware and
standalone LLM/TTS passes do not satisfy those acceptance gates. The documented
Moshi CUDA feature was checked against the same pinned source revision used in
the historical Mac trial, but that Linux build was not executed. Multi-GPU LLM
selection and older-GPU precision paths have simulated regression coverage,
not physical multi-GPU/older-GPU measurements. macOS behavior has regression
coverage; no new physical Mac trial was performed here. No training or Stage 2
work was added; model weights, caches and generated outputs remain ignored.


## 2026-11-28 13:28 +05:30 (Asia/Colombo) — UI model selection and automatic local checkpoint preparation

### Rationale

The user's launch failed because `configs/resolved-pocket.yaml` did not exist.
Earlier commands assumed completed manual asset preparation. The user requested
a simpler UI that selects CPU/CUDA/MLX independently for each specialist and
downloads/reuses the selected checkpoints without stacking generated configs.

### Changes

- `uv run --extra ui --extra models --extra mlx python inference.py --ui` now
  opens the interactive local model picker. Each component has its own model and
  device control. Start prepares missing assets before requesting microphone
  access; a separate Download / prepare button supports preparation in advance.
  Device choices persist in browser storage. Missing/unavailable requested
  devices fail before downloads; saved unavailable choices require an explicit
  change. Old generated-config paths now produce an actionable error.
- Added local **Whisper tiny.en**, the same compact **Qwen2.5-0.5B-Instruct**
  already used by the demo, and explicit public **Pocket/Alba** preparation.
  This demo needs no external ASR service or Kyutai token. The UI identifies
  Whisper as **phrase buffered**, with no semantic VAD or verified word timing;
  it is a distinct selectable demo backend, not a replacement hidden inside the
  original Kyutai adapter. Advanced Rust/Candle/MPS profiles and strict asset
  manifests remain available when explicitly launched with `--config`.
- Added frozen Torch Whisper CPU/CUDA and native MLX-Whisper, MLX-LM and
  MLX-Audio Pocket adapters. MLX is not mapped to PyTorch MPS. Selected identities
  and actual loaded devices appear in the UI/traces. CPU/CUDA Whisper/LLM use
  FP32 on CPU and native BF16 or FP16 on CUDA. Pocket retains its trained precision.
- Added device-independent HF snapshot receipts under ignored `assets/runtime/`.
  First preparation records immutable revisions and required files; successful
  preparations reuse those files offline. HF's blob cache avoids duplicate
  CPU/CUDA downloads. Existing `assets/hf-cache/hub` is reused unless HF cache
  environment variables explicitly select another location. Missing required
  files invalidate a receipt and trigger repair.
- MLX speech checkpoints use converted formats and therefore need a separate
  download once per format; Qwen reuses the same snapshot across backends. MLX
  Pocket weights/voice sidecars stay in HF storage, with a small localized config
  and symlinks rather than copied weights. Its tokenizer reference is pinned and
  prepared ahead of loading; source gated-weight references cannot become a
  runtime fallback. Public Torch Pocket weights and exported voice state are
  prepared once and shared by CPU/CUDA sessions.
- Added background setup progress/error endpoints with bounded prepared state,
  same-origin mutation checks, one active preparation/session and stale prepared-ID
  rejection. Capture/reducer ownership, generation-tagged cancellation, playback
  acknowledgements and played-history rules are unchanged. Stopping a preparation
  ends the page's wait; an already-running download can finish into the reusable
  cache. Live models remain session-owned rather than being stored in the file cache.
- Local ASR consumes contiguous capture through a bounded worker queue, including
  during playback. It recognizes bounded phrases after silence or six seconds
  of continuous input, and accounts for quiet windows with explicit sample
  bounds. ASR text carries observation availability time without invented word
  alignment/confidence. The first browser trial exposed leading silence filling
  the phrase budget and splitting a short question; quiet windows now advance
  promptly, with a regression test covering complete sample accounting.
- Added Apple Silicon-only MLX dependencies and updated `pyproject.toml` together
  with `uv.lock` (97 resolved packages). The MLX extra installs no Apple packages
  on Linux. Updated README/UI instructions and repository guidance so the simple
  path no longer requires generated YAML. No training or later-stage work was added.

### Checks

| Check | Result |
|---|---|
| `uv run ruff check .` / `uv run ruff format --check .` | Passed; 73 Python files |
| `uv lock --check --offline` | Passed |
| `uv run pytest` / `uv run --extra ui pytest` | 78 passed in each run |
| `node --test --test-isolation=none ui/tests/audio.test.js` | 6 passed |
| Cache/setup regressions | Offline reuse, missing-file repair, shared CPU/CUDA paths, unavailable-device rejection before download, setup concurrency, stale IDs and localized MLX sidecars covered |
| ASR/runtime regressions | Contiguous samples, leading silence, no fabricated alignment/VAD, native LLM cancellation and MLX-Whisper live-cache release covered |
| Mock CLI + all four Stage 1 benchmarks | Passed; zero capture gaps, overloads or runtime faults |
| Exact locked MLX release API inspection | Verified MLX-Audio 0.6.8 Pocket, MLX-Whisper 0.4.3 and MLX-LM 0.32.2 entrypoints without installing Apple binaries on Linux |

The suites still report the existing upstream Starlette/httpx deprecation
warning. Real Torch generation also reports upstream generation-configuration
deprecations; these did not prevent the checks below.

### Real Linux validation and limitations

On the RTX 4060 host, the new setup endpoint downloaded missing Whisper assets
and reused the previously cached Qwen/Pocket checkpoint blobs. Whisper at
revision `87c7102498dcde7456f24cfd30239ca606ed9063` recognized generated speech
as `What is 2 plus 2?` on both CPU/FP32 and CUDA/BF16 using the same snapshot.
The real engine with CUDA Whisper, CUDA Qwen and CPU Pocket returned
`The answer is 4.` with no capture gaps or runtime faults.

Final headless Chromium validation ran the server with `HF_HUB_OFFLINE=1`:
UI preparation, independently selected devices, actual ASR/LLM/TTS loading and
browser-rendered speech all passed from cached assets. The generated microphone
input was recognized as `What is 2 plus 2?`; confirmed played text was
`The answer is 4.` The trace captured 295,680 samples (12.32 seconds), including
150 packets during assistant playback, with zero gaps, queue overloads or faults.
Stop ended every acquired microphone track, released audio and left the server
idle. Switching to a mock scenario, restarting, and restoring device preferences
after reload passed without browser page errors. Local validation artifacts are
ignored under `runs/ui-model-picker-validation/`; the final real browser trace
is `runs/20261128-132640-9b5e39c8`. The temporary validation server on port 8777
was shut down after the checks.

These were generated-speech/fake-device browser checks, not a physical Linux
microphone or speaker-loopback test. Whisper phrase timing/accuracy is not the
Kyutai streaming-ASR acceptance result, and the compact models do not imply
general conversation quality. Native MLX numerical inference and simultaneous
MLX ASR/LLM/TTS still require an Apple Silicon trial; package/API and cancellation
contract checks do not establish hardware acceptance. Existing Mac advanced
profiles were retained but not physically rerun. Pocket CUDA/MLX remain
experimental. Weights, caches, generated WAVs/screenshots and run outputs remain
ignored; no raw microphone recording or credential was saved.


## 2026-11-28 13:54 +05:30 (Asia/Colombo) — Smooth TTS playback and completed-session model release

### Rationale and diagnosis

The user reported extremely slow streaming/playback on both CPU and CUDA TTS.
Recent local traces showed first decoded PCM in roughly 34–144 ms, but almost
every TTS request contained only two words. The default 800 ms text-lead estimate
at three words/second restarted Pocket repeatedly, giving short fragments their
own prosody and phrase-final pauses.

The browser also held playback credits until its delayed output-timestamp ACK.
With about 200 ms of output delay, the 240 ms audio queue's 120 ms refill threshold
was insufficient: the worklet drained before credits returned. Traces showed
repeated 80–100 ms ACK gaps within phrases. CPU and CUDA exhibited the same
transport pattern, so switching the synthesis device did not address that issue.

### Changes

- The interactive model-picker demo now uses a bounded four-second text lead
  (about 12 complete words, preferring punctuation) and a larger byte budget.
  Short answers can be synthesized as complete sentences. Explicit research
  profiles retain their configured commitment limits. PCM still uses 20 ms
  packets and the worklet queue stays capped at 240 ms; speculative TTS stays off.
- Split browser receipts into validated **consumed** credit returns and later
  **played** confirmations. Worklet consumption immediately permits refilling.
  Only the ordered output-timestamp confirmation commits history. Common runtime
  state separately tracks rendered audio awaiting confirmation; response completion
  and playback state wait for it. Old-generation receipts cannot free new-generation
  credits or fabricate history. Both pending collections remain bounded.
- Negotiate the optional consumption extension in `ready`; older clients/servers
  can retain combined ACK behavior. Output confirmations are serialized so timer
  jitter cannot reorder packets. Stop cancels pending timers/promises. Priority
  pause/flush behavior, continuous capture and generation rejection are preserved.
- Added browser-frame **within-phrase playback gap** telemetry to the latency
  table, trace and Stage 1 summary. It uses one browser sample clock, excludes
  phrase boundaries/intentional pauses and does not infer physical speaker timing.
- Repeated-session stress testing additionally exposed retained GPU models and
  a CUDA OOM while another GPU process was resident. Worker teardown now joins
  tracked producer threads before model references are released, and closed
  workers reject new requests. HF/MLX/Pocket adapters explicitly release session
  models/tokenizers/voice state. After session teardown, the UI collects completed
  objects and returns unused CUDA/MLX allocator blocks. Live models are not placed
  in the reusable file cache. No model/device fallback or precision change was added.
- Updated runtime guidance and UI documentation. Dependency declarations and
  `uv.lock` are unchanged. No training or later-stage policy work was introduced.

### Measured checks

On the RTX 4060 host with two Torch CPU threads, the same 11-word public test
sentence and Alba voice produced these standalone CPU results:

| Pocket request shape | Requests | Generated audio | Generation time | Time/audio duration |
|---|---:|---:|---:|---:|
| Complete sentence | 1 | 3.76 s | 0.775 s | 0.206 |
| Two-word fragments | 6 | 6.64 s | 1.523 s | 0.229 |

First PCM was about 87 ms for the complete sentence and 61–62 ms per fragment.
The model generated faster than real time in both cases; fragmentation lengthened
the spoken result and increased repeated synthesis work. This is a small fixed
sentence/seed feasibility test, not a broad speech-quality benchmark.

For the identical short response `The answer is 4.`, the previous browser trace
had two synthesis requests, 2.16 seconds of PCM and a 2.799-second span from first
to last playback ACK (including one packet's duration). The corrected browser
run used one request and 1.76 seconds of PCM rendered continuously. Browser-frame
gap p50/p95/max were all **0 ms**. A second run injected an additional **250 ms**
output-confirmation delay: playback remained continuous with **0 ms** gaps and
history still waited for its confirmations.

Final real browser traces are `runs/20261128-135305-c00d5eba` and
`runs/20261128-135319-cc10ed7d`. They used CUDA Whisper/Qwen and CPU Pocket with
generated microphone input, reused cached assets offline, returned the correct
response, and completed Stop with every capture track ended and no page/runtime
faults. After Stop, PyTorch reported **zero live allocated GPU tensor bytes** in
both runs. `nvidia-smi` process memory remained stable at 1,224 MiB across the two
sessions; process-level/context/library memory is not the same as live tensor
allocation and is not claimed to be zero.

| Regression check | Result |
|---|---|
| `uv run ruff check .` / `uv run ruff format --check .` | Passed; 75 Python files |
| `uv lock --check --offline` | Passed |
| `uv run pytest` / `uv run --extra ui pytest` | 88 passed in each run |
| `node --test --test-isolation=none ui/tests/audio.test.js` | 9 passed |
| Playback/teardown regressions | Credits before confirmation, ordered/duplicate/stale receipt rejection, bounded unconfirmed audio, delayed history, gap accounting, timer jitter/cancellation, legacy negotiation, worker join and retained-owner model release covered |
| Mock inference + four Stage 1 scenarios | Passed after runtime changes; zero capture gaps, overloads or runtime faults |

Existing upstream Starlette/httpx and Transformers generation deprecation
warnings remain. Reports and generated WAVs are ignored under `runs/tts-debug/`.
The test used generated audio and headless Chromium, not a physical microphone,
speaker loopback or subjective listening test. Larger text commitments change
interruption/history granularity; unknown partial speech still uses an explicit
interruption marker. Native Pocket cancellation and physical Mac/MLX performance
retain their documented limitations. Restart the running Python server and reload
the page to use the fixes; existing checkpoint downloads are reused.
The temporary validation server on port 8778 was shut down; other GPU processes
and the user's running demo were left untouched.

## 2026-11-28 16:30 Asia/Colombo — Fresh-input interruption handoff

### Rationale and changes

The failing trace showed two controller bugs: an acoustic takeover timeout
regenerated the old question before corrected ASR arrived, and literal
`[interrupted]` history content reached the LLM and speech. This is not required
behavior of a cascade. Acoustic takeover now cancels and waits for fresh ASR;
updated recognized input immediately supersedes active synthesis/playback.
Pending synthesis and drafting can be interrupted before the first PCM packet.
Capture bounds distinguish delayed recognition of old input from a new correction.

Interruptions are structured history metadata. Prompt construction excludes these
records, merges complete spoken fragments, and supplies correction guidance.
Generation-aware history insertion keeps late played receipts before newer user
turns. A streaming text guard removes the reserved interruption marker, including
split-token variants, before commitment or TTS. UI history hides internal records
and shows the waiting-for-recognition state. Pocket's non-thread-safe backend
drains and discards a canceled phrase before reuse when native cancellation is
unavailable. Specialists remain frozen; no policy training was added.

### Checks and limitations

- Ruff lint/format and offline lock checks passed. Both Python test commands
  passed **101 tests**; browser audio tests passed **9 tests**. Regressions cover
  late receipts, structured history, split markers, old captured audio, takeover
  without text, corrections during playback, and Pocket cancellation/reuse.
- Mock inference and all four Stage 1 benchmark scenarios completed with zero
  capture gaps, overloads or runtime faults.
- Cached CUDA Qwen prompt checks answered the corrected England question with
  London for both partial and complete prior answers, without marker text.
- A headless Chromium test fed generated question/correction speech through real
  CUDA Whisper/Qwen and CPU Pocket. It recognized both phrases, interrupted the
  India answer, and played `London is the capital of England.` Exactly two LLM
  requests occurred: original question and correction. The corrected request
  followed ASR availability by **46.6 ms**; there was no replay while waiting.
  Capture continued for **182 packets during playback**, with no capture gaps
  or runtime faults. Stop ended capture tracks and released the session.
  Trace: `runs/20261128-144354-91cc06a6`; ignored reports are under
  `runs/interruption-debug/`. The temporary port 8779 server was stopped.

Whisper still waits for a buffered phrase; controller fixes do not remove that
recognition delay. Generated input and headless playback do not validate a
physical microphone, speaker echo, subjective speech quality or Mac/MLX hardware.
Dependency declarations and the lockfile were unchanged for this correction.

## 2026-11-28 16:48 Asia/Colombo — Native 80 ms ASR and LFM3 model choices

### Rationale

The user requested true streaming ASR instead of the phrase-buffered Whisper
demo, and confirmed that the intended Liquid checkpoint was **LFM3-1.7B**.
NVIDIA's model card and the installed Transformers APIs support cache-aware
Nemotron streaming. This provides a local Python path without an ASR service,
API credentials, NeMo dependency stack or new YAML preparation steps. Kyutai's
existing Rust/Candle backend remains available for its semantic-VAD protocol;
its 80 ms input frames have an intentional 500 ms text delay for the 1B model.

### Changes

- Added `core/asr/nemotron.py`: persistent 24-to-16 kHz resampling, STFT overlap
  with correct first-window padding, native cached encoder calls and greedy RNN-T
  decoding. Attention/convolution and fixed-size LSTM state persist across chunks;
  only the current encoder outputs are retained. Decoder fragments are assembled
  into complete words. The interactive profile uses 80 ms chunks and a separate
  240 ms quiet-input rule to close an unfinished final word. Output has actual
  observation times and input-prefix provenance, without fabricated confidence,
  word alignment, semantic VAD or live flush. EOF-only padding is separately counted.
- Extracted the shared bounded local-ASR queue/worker lifecycle to
  `core/utils/asr_worker.py`; Whisper retains its phrase-buffered behavior.
  Inference mode remains inside the producer thread. Teardown joins the worker
  before dropping model references; capture stays active during playback.
- Added explicit CPU/CUDA choices for Nemotron 0.6B and LFM3 1.7B in the existing
  UI picker. Unsupported MLX combinations are disabled/rejected before download;
  existing defaults and saved choices are preserved. HF snapshots are shared
  between CPU/CUDA. Pinned revisions are Nemotron
  `ebe59e5a817142986528bbbee5dba8db7b38ed50` and LFM3
  `1da06bec6a819da10b54c67e5c90972b46d81871`. Include checkpoint Jinja templates
  in the file cache. No weights or reports enter version control.
- LFM3 uses **native Transformers**, its checkpoint chat template, thinking off,
  greedy decoding and a 1.1 repetition penalty. The streamer also filters any
  emitted reasoning spans at token boundaries. New requests keep fresh complete
  hybrid-model caches. The UI does not execute the checkpoint's Python source.
  Constrained Transformers to the verified **5.24.x** API range and updated
  `uv.lock` together; the resolved package versions/count did not otherwise change.
- The first full browser test exposed a streaming-specific commitment race:
  acoustic silence could authorize an incomplete draft while ASR was behind.
  Native ASR now publishes observed processing progress and unfinished-word state.
  The rule controller waits for both to cover the utterance before commitment,
  while retaining speculative thinking. Late punctuation attaches to the prior
  user turn without incrementing its content revision or starting another answer.
  Capture indices and processing progress are separate from wall-clock availability.
- Updated README, UI setup/limitations and repository guidance. English-only
  Nemotron profiles and unavailable semantic-VAD/device requests fail explicitly.
  No later-stage training or learned policy was introduced.

### Checks

| Check | Result |
|---|---|
| Ruff lint / format | Passed; 81 Python files |
| Offline lock consistency | Passed; 97 packages |
| `uv run pytest` | 111 passed |
| `uv run --extra ui pytest` | 111 passed |
| Browser audio Node tests / app syntax | 9 passed / passed |
| Mock inference | Passed; `runs/20261128-164649-6acfb427` |
| Four Stage 1 mock scenarios | Passed; zero capture gaps, overloads or faults; ignored `runs/stage1-streaming-model-report.json` |
| Frontend regressions | Streaming mel frames match whole-audio features for all four supported chunk contexts, including the 80 ms bootstrap boundary |
| Controller/streamer regressions | Subword completion, bounded unfinished words, ASR progress/final-word gate, invalid/future progress rejection, late punctuation, native model revision/device selection, reasoning suppression including prefilled thinking, and fresh request state |

Real checkpoint feasibility checks used generated public test speech and an
RTX 4060 host, not a physical microphone. Standalone Nemotron recognized the
question incrementally on CPU FP32 and CUDA BF16. The paced CPU run accumulated
recognition lag; CPU real-time performance is not promised. Native LFM3 CUDA
streamed `The capital of India is New Delhi.` and answered the corrected request
with `London`. In this small standalone run, first visible text was about
337 ms for the first request and 31 ms for the warm corrected request. These
are individual samples, not percentile or general hardware acceptance results.

The final headless Chromium test exercised **Nemotron CUDA → LFM3 CUDA → Pocket
CPU** with generated question/correction input. It committed only `New Delhi.`
and then `London`, with no incomplete-answer commitment, punctuation-triggered
reply or spoken internal markers. The transcript preserved the question and
correction. Capture continued for **88 packets during playback**, with zero
capture gaps, overloads or runtime faults. Within-phrase browser-frame playback
gaps had p50/p95 **0 ms**. First ASR text arrived about **755 ms** after the first
accepted capture packet, including initial input silence and decoder startup;
80 ms chunking is explicitly not an 80 ms word-latency claim.
Trace: `runs/20261128-164539-0529d3c0`; ignored reports/screenshots are under
`runs/streaming-model-debug/`. Stop ended all capture tracks and cleared the
session, and the temporary port 8780 server was shut down.

### Limitations and sources

The CPU/CUDA options are implemented; no new native MLX Nemotron/LFM3 adapter
is claimed. Physical microphone/speaker echo, subjective speech quality, long
conversations and Mac hardware remain unvalidated for these additions. Native
LFM3 reports reference convolution kernels and PyTorch reports an RNN weight
compaction warning; the measured flow succeeds, but neither optimized kernels
nor broad latency targets are claimed. An existing Starlette/httpx deprecation
warning remains. Checkpoints, generated audio and run outputs stay ignored.

References: [NVIDIA model card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b),
[Liquid model card](https://huggingface.co/LiquidAI/LFM3-1.7B),
[Kyutai model card](https://huggingface.co/kyutai/stt-1b-en_fr).

## 2026-11-28 18:41 Asia/Colombo — Stage 2 causal controller and learning package

### Rationale and scope

Implemented the approved Stage 2 plan as additive policy/training modules with
focused hooks into the existing reducer. The working rule controller remains
the default. ASR/LLM/TTS adapters, browser transport and playback code were not
rewritten. Stage 2 code and synthetic feasibility checks are distinct from
acceptance on licensed conversations or real users; the guide's acceptance boxes
are not marked passed on synthetic evidence.

### Policy and runtime changes

- Added a common four-head action vocabulary, conditional masks and shared
  categorical probability calculation for collection/training. Every Boolean
  action context has a legal no-op; forced heads contribute zero log probability.
  Masks account for earlier-head effects, pending synthesis before its first PCM,
  stale revisions, ASR readiness and conflicting answer/ACK emission.
- Added a small causal PyTorch GRU and strict, checksummed checkpoint artifacts.
  Feature names/hash, action vocabulary/hash, architecture, encoder identity,
  train-only normalization, dataset split hash, settings and seeds are saved.
  Old/incompatible artifacts fail startup. Optimizer/RNG snapshots are saved;
  full experiment resume remains Stage 3 work.
- Added opt-in recording, shadow evaluation and learned control behind the
  existing `decide(...) -> Decision` facade and dispatcher. In shadow mode the
  GRU only proposes decisions. In explicit control mode its floor head owns
  onset pausing; automatic rule pauses otherwise remain intact and are logged
  as overrides. Inference failure records a fallback to rules for the session.
  Emergency stop, generation rejection, capture, buffer limits and played-history
  contracts stay outside learned timing decisions.
- Kept the Stage 1 25-field telemetry intact and added a separate, hashed policy
  schema: **55 fields** for the telemetry baseline, presence bits, availability
  timestamps, capture indices and action context. Added actual fast-acoustic and
  ASR-progress availability times. Missing provider features stay neutral/invalid.
- Added optional frozen native HF semantic features for partial user text,
  current draft and confirmed played text. Jobs are generation/text-key tagged;
  stale results are rejected. The worker and 64-entry embedding cache are bounded
  and joined before release. A pinned encoder preparation helper reuses HF files.
  Full-width MiniLM mean-pooled features were checked; reduced-prefix dimensions
  remain an explicit, unvalidated compression option.

### Data and learning changes

- Added separate helpers under `script/policy/`, root `train.py` dispatch, one
  strict training configuration and a controller-only `policy` uv extra.
  `pyproject.toml` and `uv.lock` were updated together; the lock still resolves
  97 packages without changing their versions.
- Added manifests and NPZ episodes with checksums, annotation provenance,
  conversation/speaker/voice/scenario grouping, deterministic connected splits,
  contiguous windows, burn-in and padding masks. Full-Duplex-Bench is test-only.
  Unknown labels are excluded rather than interpreted as no-op supervision.
- Added export of actual policy traces and real-time aligned stereo preprocessing
  through the selected ASR backend. Human tracks provide floor/ACK targets;
  draft, pending-audio and compute slots are marked unavailable. Transcripts and
  future annotations cannot enter earlier observations. Original annotations are
  preserved separately. Nonzero offset/drift requires explicit prealignment.
  Weight loading finishes before the capture clock starts, preventing an initial
  catch-up burst; processing duration and EOF padding are separately recorded.
- Added SFT with capped class weights and a sum of per-head losses so sparse ACK
  labels retain their weight. WL uses causal still-speaking paths, aggregates
  pause/yield for stop windows, supports optional latency shaping and computes
  first-hit likelihood in log space. Extremely unlikely events and temporarily
  illegal hazards retain finite, useful gradients.
- Added recurrent trajectory GRPO with a fixed behavior policy per group,
  matching exogenous scenario/latency seeds, stored old joint probabilities,
  exact legal categorical reference KL, repeated full-trajectory updates and
  per-trajectory normalization. Groups come only from training-split scenarios.
  Equal rewards yield zero group advantage; WL auxiliary gradients remain.
- Added optional PPO/GAE with terminal/truncation handling, and held-out confusion,
  calibration, event-window and matched synthetic rollout reports. The simulator
  regenerates draft/queue/context state after actions. It does not model
  counterfactual human reactions, echo or tool side effects.
- Added [Stage 2 usage](stage2-usage.md), updated README and repository guidance.
  Checkpoints, generated speech, source data and reports stay in ignored paths.

### Checks and evidence

| Check | Result |
|---|---|
| `uv run ruff check .` / `uv run ruff format --check .` | Passed; 102 Python files |
| `uv lock --check --offline` | Passed; 97 packages |
| `uv run pytest` / `uv run --extra ui pytest` | **140 passed** in each run |
| Browser audio tests | **9 passed** |
| New policy regressions | 29 tests cover legal no-ops, conditional/joint probability parity, causal/streaming GRU output, schemas/checksums, missing/future/stale features, burn-in/padding, split leakage, human-channel import, WL hazards/gradients, forced heads, zero-variance groups, terminal/truncated GAE, repeated updates, reference freezing, shadow isolation and sparse-head loss weighting |
| Original mock inference | Correct response; `runs/20261128-183658-9a12fb92` |
| Original four Stage 1 benchmark scenarios | Zero capture gaps, overloads or faults; `runs/stage2-stage1-regression.json` |
| SFT/WL checkpoint engine integration | Eight bounded replays across the original four scenarios; no capture gaps, overloads or runtime faults; `runs/stage2/engine-replay-report.json` |
| Learning smoke runs | SFT, SFT+WL, GRPO and PPO complete; CPU repeatability and repeated-update/reference tests pass |

The frozen native encoder check used
`sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, full width 384. The mock-specialist
runtime produced **1,207-field** observations, with available user embeddings on
11 of 40 ticks, no future availability and successful worker/model release.
Trace: `runs/20261128-182717-c3bde486`. This tests the real encoder integration,
not real ASR/LLM/TTS speech quality.

The stereo importer also processed **6 seconds / 75 ticks** of generated speech
with real Nemotron CUDA BF16. It recognized both India and England, retained real
arrival timing, and left unobservable queue/draft supervision invalid. Final
processing time was about **6.31 seconds**, excluding model load, including EOF
drain. Reports are under `runs/stage2/preprocess/`. Generated input is not a
licensed human conversation or a physical microphone acceptance test.

The real browser shadow test used **Nemotron CUDA → LFM3 CUDA → Pocket CPU** and
the experimental CPU GRU. It committed the India answer and then `London` after
the correction, without page errors or spoken internal markers. All **97 policy
ticks** recorded GRU proposals while rules controlled audio. Tick computation
p50/p95 was **2.50/6.34 ms** on this host. Capture continued for **85 packets during
playback**, with zero capture gaps, overloads or runtime faults; within-phrase
browser-frame playback gaps had p50/p95 **0 ms**. Stop ended capture tracks and
released the session. Trace: `runs/20261128-182814-bbc655f5`; reports are under
`runs/stage2/`. The temporary port 8781 server was shut down.

### Limitations and benchmark result

The small experimental SFT+WL checkpoint did **not** beat the rule baseline.
On the held-out synthetic windows it missed both positive interruption windows
while rejecting four negative windows. Matched synthetic mean reward was about
**-0.4875 for the GRU vs 0.5125 for the masked heuristic**. These are simulator
results, not real-dialogue measurements. The checkpoint stays experimental;
rules remain the default and shadow mode is the documented first step.

No licensed/consented corpus was supplied or downloaded. Real-dialogue SFT/WL
calibration, semantic-policy quality, physical microphone/echo behavior, Mac
hardware and Stage 3 interactive training/promotion remain unvalidated. The
synthetic RL path explicitly rejects semantic checkpoints rather than inventing
semantic observations. Existing Starlette/httpx, native RNN compaction and LFM3
reference-kernel warnings remain. No speech specialist was trained or changed.

## 2026-11-29 18:54 Asia/Colombo — Training guide: objectives, datasets and code references

**Rationale:** document how the implemented policy is trained, including the
architecture, objective equations, dataset roles and exact source locations,
without presenting roadmap datasets or synthetic experiments as established
real-dialogue results.

**Changes:** added [training.md](training.md) and linked it from the documentation
index and Stage 2 usage guide. The guide follows data preparation → SFT → SFT+WL
→ GRPO or optional PPO, explains conditional action probabilities, WL survival
likelihood, group advantages, clipped actor/value losses, reference KL, GAE and
the simulator's actual reward formula. It includes commands, checkpoint and
evaluation behavior, and a file/symbol map for the architecture and loss code.
Dataset names distinguish the implemented synthetic/runtime sources from Fisher,
Switchboard and CANDOR candidate inputs and evaluation-only Full-Duplex-Bench;
external dataset descriptions link to primary sources.

**Checks:** `uv run ruff check .` passed;
`uv run ruff format --check .` passed (103 files);
`uv run pytest` passed (140 tests, one existing Starlette/httpx deprecation
warning). All 57 local links across the new guide and its two updated entry
pages resolve; code/math fences are balanced, the documented baseline feature
dimension matches `ObservationSchema`, and `git diff --check` passed.

**Limitations:** documentation only. No model, runtime, optimizer, configuration
or dependency code changed; no corpus was downloaded and no new training or
hardware acceptance experiment was performed. The guide explicitly describes
synthetic-only RL collection, terminal-only PPO rewards, absent corpus-specific
download adapters and the experimental checkpoint's limits.

## 2026-11-30 16:22 Asia/Colombo — Illustrated Stage 1 full-duplex architecture blog

**Rationale:** explain the developed Nemotron 0.6B → LFM3 1.7B → Pocket TTS
demo as an accessible, detailed architecture article grounded in executable
code. Keep the requested scope to frozen specialists and deterministic rules,
and distinguish the implemented demo from the numbered design backlog.

**Changes:** added [stage1-full-duplex-blog.md](stage1-full-duplex-blog.md),
approximately 6,300 words organized into sixteen steps, and linked it from the
documentation index. The article explains repository ownership, continuous
capture, persistent resampling/STFT overlap, cached RNN-T decoding, observed
ASR progress and final-word commitment gates, single-writer state reduction,
rule decisions, fresh LFM3 request caches and reasoning suppression, bounded
Pocket phrases, generation cancellation, browser consumption/played receipts,
conservative history, model selection/cache preparation, cleanup, trace
interpretation, and validation limitations. It documents the browser silence
slider's override of both quiet intervals and the distinction between generic
and interactive phrase-window settings.

Added two SVG diagrams, two looping GIFs, and two static PNG alternatives under
`docs/assets/stage1/`. The original illustrations are reproducible through
[script/render_stage1_blog.py](../script/render_stage1_blog.py); Pillow is an
isolated documentation-rendering dependency, with no project dependency or lock
change. Animations explicitly identify their phases as conceptual and contain
no recorded audio. No runtime, model, UI behavior, or configuration was changed.

**Checks:**

- `uv run ruff check .` and `uv run ruff format --check .` passed, covering
  105 Python files.
- `uv run pytest` and `uv run --extra ui pytest` each passed all 140 tests
  (24.68 s and 24.60 s), with the existing Starlette/httpx deprecation warning.
- `node --test --test-isolation=none ui/tests/audio.test.js` passed all nine
  browser audio tests.
- Mock correction inference completed. All four Stage 1 benchmark scenarios
  completed with zero capture gaps, queue overloads, or runtime faults; the
  correction scenario explicitly rejected one stale PCM packet. The summary
  remains outside version control at `/tmp/duplex-blog-validation/stage1-report.json`.
- All 42 article-local references resolve; code fences are balanced, and the
  article contains no later-stage learning discussion. Both SVGs parse and were
  rasterized for visual inspection. Every GIF frame decoded successfully:
  56 frames / 14.84 s and six frames / 13.20 s, both at 1280 × 800 with looping
  enabled. Diagram previews and animation phases were visually reviewed.
- `git diff --check` passed. Validation used a writable temporary uv cache.

**Limitations:** no new physical microphone, speaker/echo, real-checkpoint,
speech-quality, or hardware acceptance trial was performed. The article labels
the 28 November generated-speech browser evidence as historical rather than a
new measurement. Initial sandboxed async checks hung; a minimal
`asyncio.to_thread()` reproducer also hung during event-loop shutdown. The same
reproducer shut down cleanly outside the sandbox, where the complete Python
suites and mock runtime checks then passed. No runtime workaround was introduced.

## 2026-11-30 16:31 Asia/Colombo — Concept-first full-duplex architecture article

**Rationale:** the user clarified that the blog should explain the architecture,
its reasoning, and the rules coordinating the Stage 1 pipeline, without a
repository tour or demo UI guide. Read the requested editorial reference,
[How we built Duo](https://duplexio.ai/blog/how-we-built-duo/), and used its
problem-to-architecture progression as a structural reference for original
prose about this different, frozen-specialist system.

**Changes:** rewrote [stage1-full-duplex-blog.md](stage1-full-duplex-blog.md) as
an approximately 4,100-word article titled “Building a voice assistant that can
listen while it speaks.” Removed directory listings, source-file tours, setup
commands, model-picker instructions, UI details, benchmark instructions, and
historical performance results. The article now develops continuous input,
specialist assembly, private drafting, separate stream clocks, seven
coordination rules, correction handling, generation invalidation, output
confirmation, conservative memory, and bounded state as a connected conceptual
explanation. Its rule descriptions remain grounded in the implemented Stage 1
behavior; no later-stage learning mechanisms were added.

Replaced the module-map illustration with a high-level architecture diagram,
added an original parallel-stream timeline, and revised both animations and the
speech-lifecycle diagram to remove repository and browser-specific terminology.
The article now embeds three SVG diagrams and two GIFs, retaining static PNG
alternatives for the animations. Updated the figure generator and documentation
index to match the new framing and title.

**Checks:** `uv run ruff check .` and `uv run ruff format --check .` passed
(105 Python files). `uv run pytest` passed all 140 tests in 24.95 seconds with
the existing Starlette/httpx deprecation warning; it used the previously
authorized sandbox exception for the verified asyncio shutdown issue. All seven
local article image/fallback references resolve. The article was checked for
absence of repository/UI walkthroughs and later-stage learning discussion.
All three SVGs parse, rasterize, and keep text within their outer margins;
their previews were visually reviewed. Both regenerated GIFs decode completely
(56 frames / 14.84 seconds and six frames / 13.20 seconds at 1280 × 800).
`git diff --check` passed.

**Limitations:** documentation and illustration changes only. No specialist,
runtime, UI behavior, dependency, or configuration was changed. Illustrations
show conceptual ordering and carry no measured latency claim. No new hardware,
physical microphone, echo, or real-model experiment was performed, and the
article does not attribute the reference system's model mechanisms to this
rule-coordinated cascade.

## 2026-11-30 17:13 Asia/Colombo — Light voice workspace and coordinated pause

**Rationale:** simplify the demo around the requested interaction: choose models
in a sidebar, control a session in one square card, see assistant activity in a
second square card, and follow both voices through audio tracks and transcripts.

**Changes:** replaced the dark dashboard with a light, responsive workspace.
Model/device selection now sits in the sidebar, with microphone and timing
options under collapsed session settings. The central pair of square cards
contains accessible Start/Pause/Stop controls and a CSS assistant visual with
listening, thinking, speaking, paused, and idle states. Speaking animation is
driven by confirmed playback activity; reduced-motion preferences disable it.
User and assistant tracks show a bounded eight-second energy history, followed
by recognized user text and complete confirmed assistant phrases. Tracks use
elapsed-time buckets, preserving silent intervals regardless of update rate.
User transcripts retain earlier turns. Private drafts, metrics, events, and
summary download remain available in collapsed session details. Mock tone
labels, explicit provider/device selection, and first-use cache preparation
remain available. Updated the UI guide for the new layout.

Added a reducer-owned manual output hold and WebSocket pause/resume messages.
Pause keeps capture and ASR active, blocks new speech dispatch and PCM delivery,
and remains separate from automatic acoustic pauses. Resume reconciles fresh
recognized input before releasing queued audio. Capture onset still records
the proper interruption boundary when held audio is awaiting playback. Output
credits and played confirmation remain separate; in-flight valid receipts do
not reopen audio space during a hold. Manual holds survive generation flushes,
and deliberate pause time is excluded from playback/scenario failure deadlines.
Stop retains priority invalidation and releases worklets, tracks, timers, and
model resources. No specialist, checkpoint, dependency, or lock change was made.

**Checks:**

- `uv run ruff check .` and `uv run ruff format --check .` passed, covering
  105 Python files; JavaScript syntax and `git diff --check` passed.
- `uv run pytest` and `uv run --extra ui pytest` each passed all 142 tests
  (24.83 / 24.91 seconds), with the existing Starlette/httpx warning.
  New regressions cover continuous capture and in-flight receipts during a
  manual hold, and correction-driven revision before resumed playback.
- `node --test --test-isolation=none ui/tests/audio.test.js` passed all eleven
  tests, including time-based silent gaps and bounded/reset audio histories.
- Mock CLI inference returned `Four.`. All four Stage 1 mock benchmarks had
  zero capture gaps, overloads, or runtime faults; the correction scenario
  explicitly rejected one stale PCM packet.
- Actual headless Chromium exercised the page/worklets at 1440 × 1100 and
  390 × 844. Both desktop center cards measured 413 × 413; neither viewport
  overflowed horizontally. Sidebar model selection, saved preferences,
  listening/thinking/speaking/paused/idle visual states, ordered playback
  receipts, both transcripts, corrected-turn retention, stop during a hold,
  restart, and synthetic microphone-track cleanup passed without page errors.
- A browser output hold lasted **22.43 seconds**, exceeding the acoustic
  takeover, playback watchdog, and scenario idle intervals, then resumed and
  completed successfully. Its 120 capture packets / 57,600 samples remained
  contiguous. The correction session preserved 240 packets / 115,200 samples.
  The checked browser traces had zero overloads or runtime/shutdown faults.
  Screenshots, traces, scripts, and reports remain outside version control
  under `/tmp/duplex-light-ui-validation/`.

**Limitations:** browser validation used explicitly labelled mock tones and a
synthetic browser microphone, not a physical microphone, speaker/echo test, or
real-checkpoint speech-quality measurement. Python async and local browser checks
used the previously authorized sandbox exception for the verified wakeup issue.
The temporary port-8791 QA server was shut down. Restart an existing demo server
and reload its page to use the new pause/resume protocol.

## 2026-11-30 20:28 Asia/Colombo — Adjustable ASR context and smoother interruption timing

**Rationale:** avoid interpreting an unfinished cancellation prefix as the full
request, including “stop thermodynamics explain motion,” while keeping speech
output independent of ASR-to-LLM collection. Make timing adjustable without
blocking capture, synthesis, or priority Stop.

**Changes:** added `scheduler.context_window_ms` (default 160, range 0–1000 ms)
and `scheduler.barge_in_grace_ms` (default 160, range 0–400 ms), with independent
sliders under sidebar Session settings. Choices persist in browser storage and
travel in the session Start request; explicit zero disables either delay, and
omitted fields preserve configured profiles. Session settings remain locked
during a run. No dependency or model asset changes were made.

Added `core/policy/utterance.py` for bounded causal word collection and narrow
English cancellation/replacement interpretation. Raw transcripts/history remain
unchanged; a recognized compound instruction receives an explicit clause
boundary in LLM context, with voice-input guidance covering punctuation loss,
topic switches, negation, and incomplete replacement requests. A completed
stop-only turn is handled by the controller without asking the LLM for an empty
response. Later requests remain eligible, with a fresh revision budget. A
handled cancellation is tracked per utterance so its replacement response is
not canceled by its own prefix. Continuous arrivals have a collection bound of
`max(640 ms, selected context window)`; the existing request debounce and
ASR-progress/final-word commitment gates remain in place.

Acoustic overlaps now retain their onset text/sample/revision boundary while
current output continues through the selected grace interval. Sustained speech
pauses independently of text collection, while short observed acknowledgements
can pass without a pause. Delayed words from older captured input remain
separate from the new utterance. Normal browser pause/resume uses a bounded
40 ms gain ramp, retaining partial packet offsets and confirming only completed
packets. Priority flush, explicit cancellation, manual interruption, and Stop
remain immediate and reject stale generations. No ASR alignment, confidence,
semantic VAD, live flush, or general punctuation restoration was invented.
Added raw/derived utterance, context-wait, and onset-availability trace fields;
updated the UI guide with timing semantics and limits.

**Checks:**

- Ruff lint and formatting passed (107 Python files), JavaScript syntax checks
  passed, and `git diff --check` passed.
- `uv run pytest` and `uv run --extra ui pytest` each passed **163 tests**
  (31.27 / 31.30 seconds) with the existing Starlette/httpx warning. After the
  final stop-turn revision-budget reset, all **18 utterance tests** passed
  again in 6.32 seconds. Coverage includes streamed topic switching, raw-history
  preservation, stop-only recovery, negation, context/grace independence,
  bounded collection, short/sustained activity, and actual UI config overrides.
- Node audio tests passed **13 tests**, including smooth gain ramps, retained
  partial packets, no premature played receipts, and emergency flush during a
  fade. Existing consumption-credit, stale-generation, and capture checks pass.
- Mock inference returned `Four.`. All four Stage 1 scenario benchmarks
  completed without capture gaps, queue overloads, or runtime faults.
- Actual Chromium exercised the new controls at 320/240 ms, persisted those
  values and 0/0 ms across reloads, verified disabled controls during sessions,
  pause/resume ramps, confirmed transcripts, stop/restart, responsive layout,
  and synthetic microphone-track release with **zero page errors**. The mock
  backchannel session made one LLM request with **zero pauses**. The correction
  made two requests and one pause after the configured onset grace. Both kept
  all **115,200 captured samples** contiguous. Within-phrase render gaps were
  p95/max **0/0 ms** (148 and 181 measured packet gaps); capture continued for
  154 and 126 packets during playback respectively.
- An explicit offline smoke test loaded the already cached pinned LFM3 on CUDA.
  The normalized example produced `Motion is the change in position over time.`
  Negated-stop and stopping-distance cases also produced substantive answers.
  No checkpoint download, ASR/TTS substitution, or specialist training occurred.
  Reports and screenshots remain outside version control under
  `/tmp/duplex-context-validation/`.

**Limitations:** this is a small deterministic interpretation rule set, not a
general intent parser or punctuation model. The browser checks used mock tones
and a synthetic microphone; the real-model check covered text generation only.
Physical microphone/speaker echo, real ASR on these utterances, subjective speech
quality, and broad conversational naturalness were not acceptance-tested.
The native LFM3 reference-kernel and dtype-deprecation warnings remain. Async,
CUDA, and browser checks used the previously authorized sandbox exception.
The temporary port-8792 server was shut down; restart an existing demo server
and reload its page before using the new timing controls.

### 2026-11-30 20:55 Asia/Colombo — Visible speech latency and continuous session context

**Rationale:** expose response latency beside the main conversation, preserve
context across requests until Stop, and prevent longer sessions from failing
when their prompts exceed the selected model's context budget. Keep capture,
interruption handling and playback independent of prompt preparation.

**Changes:**

- Added a compact top-right speech-end-to-first-audio readout, a secondary
  speech-onset value and ASR/LLM/TTS timings. Live receipt timing maps capture
  sample indices through resampling and uses one browser clock; a clearly
  labelled server-TTS-ready estimate is the fallback. Neither is a physical
  speaker-output measurement, and stage timings must not be summed.
- Bound input start/end samples and availability timestamps to each response
  and its PCM. A newer utterance cannot change an older response's measurement.
  Browser timestamp rings and server timing maps remain bounded; no microphone
  audio is retained for the readout. ASR first-word timing resets on detected
  input turns instead of including initial session silence.
- Scripted sessions now remain open after a fixture. Next scripted turn reuses
  the same engine, ASR stream, model instances, trace and history, with contiguous
  sample offsets. Stop ends the session; the optional 30-second test still
  auto-stops. Live microphone follow-ups already share an engine and remain so.
- Added stable conversation entry IDs and append-only `conversation` upserts in
  the trace. The browser retains session text independently of the bounded
  prompt cache, reconciles late complete playback and punctuation, and includes
  conversation/context details in the downloaded summary. Paused backchannel
  acknowledgements are recorded on resume. Idle scripted playback activity
  becomes quiet instead of repeating stale acoustic features.
- HF and MLX fit prompts with their real chat templates, reserving reply tokens
  and removing whole oldest exchanges only on overflow. System instructions
  and the latest request are retained; an oversized latest request fails
  explicitly. The UI reports excluded older context. Normal prompts tokenize
  once; overflow uses a logarithmic search without an extra model call. Each
  request still starts with fresh model state, including LFM3's hybrid cache.
- Preserved the 64-entry runtime cache; the browser view is bounded at 2,048
  entries / 1 MiB, while the local trace journals the complete session. Drafts,
  partial unheard assistant text and interruption markers stay out of dialogue.
  Existing adjustable ASR settling, interruption grace, fades, consumption
  credits and confirmed-playback history contracts remain in use.

**Checks:**

- `uv run ruff check .`, `uv run ruff format --check .` (108 Python files),
  and `git diff --check` passed. `uv run pytest` and `uv run --extra ui pytest`
  each passed **166 tests** (34.24 / 34.30 seconds), with the existing
  Starlette/httpx deprecation warning. Tests cover actual repeated WebSocket
  requests containing the prior confirmed exchange, history isolation/late
  replacement, token-budget fitting, and latency attribution during new speech.
- Node audio checks passed **15 tests**, including resampled timestamp mapping,
  first-packet-only latency, unknown/expired observations, bounded transcript
  retention and late playback reconciliation, alongside existing fade, flush,
  capture and acknowledgement checks.
- Mock inference returned `Four.`. The separate four-scenario Stage 1 benchmark
  passed with zero capture gaps, overloads and runtime faults. An initial
  concurrent benchmark process exited with SIGTERM before producing a report;
  the independent rerun completed all four scenarios successfully.
- Actual Chromium ran basic → correction → backchannel with one Start and two
  Next scripted turn actions. The final run preserved all **288,000 samples**,
  captured **294 packets during playback**, and measured maximum within-phrase
  render gap **0 ms**. Session text and trace stayed continuous; Stop/new Start
  reset history and latency; pause/resume, summary export, mobile layout and
  audio-context/microphone release passed with zero page errors.
- A separate temporary browser harness used generated microphone pulses,
  synthetic ASR arrivals and mock TTS tones through the actual worklets. Two
  turns populated browser-receipt latency (**738 / 721 ms** in this harness),
  retained their transcripts, and released their generated tracks on Stop.
  These values are infrastructure checks, not real speech latency measurements.
- The already cached pinned LFM3 ran offline on CUDA: a follow-up returned
  `Your name is Mira.` using prior context. A synthetic oversized transcript
  omitted 38 old messages, retained 25, used **1,932 input + 64 reserved output
  tokens within 2,048**, and still answered the latest name question correctly.
  Its warm short follow-up first-text time was about 36 ms; that is text-only
  generation, not end-to-end speech latency. No downloads or training occurred.
- Reports/screenshots remain in `/tmp/duplex-session-validation/`. Temporary
  loopback QA servers on ports 8793 and 8794 were shut down after validation.

**Limitations:** bounded recent context does not provide unlimited LLM recall.
The trace retains the session journal when prompt/display windows evict older
entries. Energy-based speech timestamps and capture-frame arrival times are
estimates, not alignment. Physical microphone/speaker echo, native Nemotron plus
Pocket-TTS end-to-end latency, and subjective naturalness were not acceptance
tested; native MLX execution was not available here. LFM3's existing reference
kernel and dtype-deprecation warnings remain. Async, CUDA and browser checks
used the established sandbox exception. Restart the demo server and reload the
page to use the new session and audio metadata protocol.
