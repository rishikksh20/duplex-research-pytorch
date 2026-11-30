# Streaming and rule-based orchestration demo

This local test harness uses the **same `core.duplex.DuplexEngine` and frozen
specialist adapters as CLI inference**. `core/policy/rules.py` makes deterministic
decisions; no trained conversational controller, SFT, RL or policy checkpoint is
loaded. The UI has no Node build or external asset dependencies.

## Start the local model picker

From the repository root, on Linux or Apple Silicon:

```bash
uv run --extra ui --extra models --extra mlx python inference.py --ui
```

Open **http://127.0.0.1:8765**. Choose models and devices in the sidebar and click
the **Start** play button, or **Download / prepare** to cache files before using
the microphone. No `resolved-*.yaml`, API key or separate ASR server is required.
Unavailable devices are disabled; a saved device that becomes unavailable must
be changed explicitly. Device choices are remembered by this browser.

The light workspace has two square cards: session controls and an assistant
animation that responds to confirmed playback activity. Two eight-second audio
activity tracks sit below them, followed by the recognized user transcript and
the assistant's complete, confirmed spoken phrases. The tracks show observed
energy, not saved recordings. Scripted scenarios remain labelled as mock tones.

**Pause** holds assistant output and changes to **Resume**. Microphone capture
and recognition continue during that hold. Resume first reconciles any new
recognized speech before releasing queued audio, so a correction cannot resume
an obsolete answer. **Stop** ends the session and releases audio resources.
Microphone checks and the silence/session-limit controls are under **Session
settings** in the sidebar. Draft text, events, timings, and summary download are
available in the collapsed **Session details** section.

### Adjust conversational timing

Under **Session settings**, two independent controls default to **160 ms**:

- **ASR context window** groups recently observed words before starting or
  revising an LLM draft. It does not sleep on the capture/playback loop or
  suspend existing TTS. Ongoing word arrivals are capped at a collection wait of
  `max(640 ms, selected window)` to avoid starving speculative preparation.
  The separate 240 ms request debounce and response-silence/ASR-tail gates still
  apply. Set the window to 0 to disable collection delay.
- **Interruption grace** lets a brief acoustic overlap pass while current audio
  continues. Sustained speech pauses output after the selected grace interval,
  preserving the original onset's sample boundary for delayed ASR. Set 0 to
  disable the grace. Normal browser pause/resume transitions use a 40 ms gain
  ramp; a recognized explicit cancellation and the Stop button flush without
  waiting for that ramp or the text window.

These choices are remembered in this browser and apply on the next Start.
During an active session they are locked with the other session settings.
They are tuning parameters, not guarantees of human-like behavior or measured
word/response latency. ASR latency and queued device audio remain separate.

The controller distinguishes a narrow leading spoken cancellation from a
replacement request. For example, the raw transcript
`stop thermodynamics explain motion` stays unchanged in history and traces,
while the LLM context receives `stop thermodynamics. explain motion`. A bare
stop cancels the current answer without requesting an empty LLM response;
recognition remains active, and a later replacement request can still proceed.
Incomplete prefixes such as `stop thermodynamics explain` are held while the
user is speaking. Negated stops and ordinary phrases such as `explain stopping
distance` remain ordinary requests. This is a small English rule set, not a
general punctuation-restoration model or semantic VAD. Diagnostics record raw
and derived utterances plus actual context-collection wait times.

| Component | CPU / NVIDIA CUDA | MLX on Apple Silicon |
|---|---|---|
| ASR | `openai/whisper-tiny.en` | `mlx-community/whisper-tiny.en-mlx` |
| Streaming ASR | `nvidia/nemotron-speech-streaming-en-0.6b` | Not enabled in this demo |
| LLM | `Qwen/Qwen2.5-0.5B-Instruct` | Same HF snapshot through MLX-LM |
| LFM3 LLM | `LiquidAI/LFM3-1.7B` | Not enabled in this demo |
| TTS | Public Pocket preset, Alba | `mlx-community/pocket-tts`, bundled Alba sidecar |

This local Whisper path is **phrase buffered**: it emits text after a pause or
at most every six seconds of continuous input, while capture continues through
playback. It has neither Kyutai semantic VAD nor verified word alignment. Quiet
windows are explicitly accounted for without inventing recognized words. Use
the original Kyutai worker profiles below when testing that specialist's true
streaming/semantic-VAD behavior. No model is silently substituted in those profiles.

For Linux streaming tests, run the same command above and choose **Nemotron →
CUDA**, **LFM3 1.7B → CUDA**, **Pocket → CPU**. No NeMo installation, ASR server,
API key, or extra YAML is required. Defaults and saved choices remain explicit;
choose the new models in their dropdowns. CPU is available for both checkpoints,
but the CPU Nemotron feasibility run fell behind real time on this host.

Nemotron uses native Transformers cache-aware RNN-T at 16 kHz internally. Capture
remains continuous 24 kHz, with one persistent resampler and overlapping STFT
windows. Its encoder consumes **80 ms chunks** after the initial frontend window.
Text appears at lexical boundaries; an unfinished final word is closed after
240 ms of quiet input in the interactive profile. This is distinct from the
controller's 640 ms silence rule. Neither a word every 80 ms nor 80 ms end-to-end
latency is promised. The controller waits for observed ASR processing progress
and final-word completion before committing speech, so GPU recognition lag cannot
authorize an incomplete speculative answer. Late punctuation attaches to the
preceding user turn and cannot trigger another reply.

Encoder attention/convolution caches and the decoder LSTM persist across chunks.
Only the current encoder output is retained; an unbounded transcript of encoder
features is not accumulated. This adapter exposes **no semantic VAD, ASR
confidence, verified word alignment, or live flush**. Input-prefix sample bounds
and emission-frame metadata are provenance, not word alignment. EOF-only padding
is counted separately from real captured samples. Unsupported French/device
profiles fail explicitly.

LFM3 uses the native Transformers implementation and checkpoint chat template,
`enable_thinking=False`, greedy decoding, a 1.1 repetition penalty and a bounded
context/output budget. Reasoning tokens are filtered from speech even if emitted.
Each new request has fresh complete hybrid-model cache state. Both new model
revisions are pinned in the catalog and share their CPU/CUDA file cache. The
Transformers 5.24.x range is pinned for the verified native streaming interfaces;
the demo does not execute downloaded model Python files.

Model references: [Nemotron card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b),
[LFM3 card](https://huggingface.co/LiquidAI/LFM3-1.7B),
[Kyutai STT card](https://huggingface.co/kyutai/stt-1b-en_fr).
Kyutai's existing Rust/Candle backend also consumes 80 ms frames, with the 1B
model's intentional 500 ms text delay and semantic-VAD/word-timing protocol.
It remains an advanced profile; it was not added as a native Python UI selection.

The server checks devices before downloading. CPU/CUDA share checkpoint files,
not separate per-device copies. MLX speech models use converted formats; those
are separate downloads once per format, then reused. The HF cache honors
`HF_HOME` / `HF_HUB_CACHE`, reuses the earlier `assets/hf-cache/hub` if present,
and otherwise uses the standard HF cache. Automatically pinned revision receipts
and prepared Pocket voice assets live under ignored `assets/runtime/`.
Successful preparations are reused offline; deleting a required file invalidates
that cache receipt and triggers repair on the next preparation. Model versions
stay pinned by those receipts until deliberately refreshed. Downloads resume via
HF caching after a failed request. No raw microphone recordings are saved.

The page shows setup progress and errors before requesting microphone access.
Opening the page does not download weights. Stop during preparation cancels the
page's wait; any download already running finishes into the server cache. Models
load fresh for each session, and shared caches contain files rather than live
conversation state. Only one session/preparation runs at a time. Prepared IDs
from an older selection are rejected, so a stale tab cannot load changed devices.

CUDA selects native BF16 when supported, otherwise FP16 for Torch ASR/LLM;
CPU uses FP32. Pocket retains its trained precision. Default TTS is CPU to limit
GPU contention; its CUDA and native MLX paths are experimental. MLX is not MPS:
these adapters use MLX-LM, MLX-Whisper and MLX-Audio, with dependencies restricted
to Apple Silicon by uv markers. Linux cannot validate their physical behavior;
the existing explicit MPS/Metal setup is still available below.

## Run with mock specialists

From the repository root:

```bash
uv sync --locked --extra ui
uv run --extra ui python inference.py --ui --config configs/mock.yaml
```

Open **http://127.0.0.1:8765**, select a scenario, and click **Start session**. Audio
begins from this user gesture. The scenarios exercise the complete streaming
transport, delayed commitment, interruptions, and playback acknowledgements.
Mock ASR emits scripted words and mock TTS produces tones, so these runs do not
measure speech recognition or synthesized-voice quality. Microphone recognition
requires real ASR. Mixed profiles are labelled explicitly.

### Check your microphone first

**Check microphone** works with every profile, including the default mock launch.
Choose **Default microphone** or a particular device, click the check button,
grant access, and speak. The **User input** waveform and RMS value show actual
captured audio. The device label and AudioContext sample rate appear under the
button. Click **Stop** to release the microphone and audio context before starting
a session. This local check does not open a model session, upload audio, transcribe,
or save a recording.

Selecting **Live microphone** with mock ASR displays the reason Start is disabled
and opens real-model setup guidance. The explicit mock-profile command runs scripted
fixtures; granting microphone permission alone cannot turn those into recognition.

The page detects and displays **server OS/version/architecture** and **browser OS**
separately. Detection recommends an overlay; it does not change devices or models.
On macOS, enable the browser in **System Settings → Privacy & Security → Microphone**
and allow microphone access for this localhost site. If an input is unplugged,
select Default microphone and retry. Stop also cancels pending audio setup and
releases a stream granted after cancellation.

## Run with real ASR → LLM → TTS

Prepare the real models, local Pocket assets, immutable revisions and Kyutai
worker as described in the root README. Then run:

```bash
uv sync --locked --extra ui --extra models
uv run --extra ui --extra models python inference.py --ui \
  --config configs/local.yaml \
  --config configs/resolved-pocket.yaml \
  --config configs/resolved-assets.yaml \
  --config configs/browser.yaml
```

Select **Live microphone**, start a session, and grant microphone access. The
browser requests echo cancellation, noise suppression and automatic gain control;
these are best-effort browser constraints. Headphones make interruption tests
more reliable. Browser capture remains connected while assistant output plays.
Only one session is admitted at a time; page reload/disconnect creates a new one.
Models load when a session starts, not when the page opens. Startup failures are
shown on the page instead of silently switching providers.

Select **Session limit → 30-second test** for a bounded live check. The timer
starts on the server's ready message, after model loading, and automatically
stops the session and releases browser audio. Ask a short question, then pause
to leave time for the reply. Until Stop remains available for longer sessions.

### Linux / NVIDIA CUDA

The macOS setup below remains unchanged. Linux uses explicit additional overlays:

| Profile | ASR worker | LLM | Pocket TTS | Acoustic features |
|---|---|---|---|---|
| `linux-cuda.yaml` | CUDA | CUDA, native BF16 when supported, otherwise FP16 | CPU | CPU |
| Above + `linux-cuda-tts.yaml` | CUDA | CUDA | CUDA, original model precision | CPU |
| `cpu.yaml` | CPU (start worker with `--cpu`) | CPU/FP32 | CPU | CPU |

The first profile is a starting configuration for shared-GPU latency experiments,
not a measured optimum. It caps LLM context at 2,048 tokens. The optional TTS
profile moves Pocket weights to CUDA **before** importing its voice cache, leaves
the model's trained precision intact, and copies generated PCM back to CPU for
transport. Frozen/eval weights, mutable per-request caches and no-grad generation
are preserved. The adapter forwards a producer stop event when the installed
Pocket API supports it. Locked Pocket 1.1.1 lacks that API: cancelled PCM is
discarded while its bounded current phrase drains, before the non-thread-safe
instance can synthesize another phrase. A timeout fails rather than reusing
unfinished model state. ASR and LLM work continue independently during this drain.

Pocket's upstream GPU path is experimental. It can help on some CPU-limited
machines, but competing with ASR/LLM on a single GPU may worsen end-to-end latency.
Compare CPU and CUDA TTS on your host before selecting the final profile. See the
[Pocket GPU guidance](https://github.com/kyutai-labs/pocket-tts#running-on-gpu).

1. Verify the NVIDIA driver with `nvidia-smi`, then install the locked model/UI
   extras using `uv sync --locked --extra ui --extra models`. The locked Linux
   torch wheel includes CUDA runtime dependencies; its driver must support that
   build. `nvidia-smi` alone does not prove that PyTorch can run CUDA. If a different
   Torch/CUDA build is needed for your driver, resolve it deliberately in the uv
   project and update the lock, preserving platform markers for macOS. See the
   [uv PyTorch installation guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

2. Run the hardware preflight, optionally with the TTS CUDA overlay:

   ```bash
   uv run --extra models python -m script.check_hardware \
     --config configs/local.yaml --config configs/linux-cuda.yaml \
     --config configs/linux-cuda-tts.yaml --require-cuda --probe-tensors
   ```

   This downloads no model weights. It reports GPU names/memory, requested devices,
   native precision support, and a small synchronized CUDA matrix operation per
   selected local backend. It exits with status 2 on an unavailable device or
   failed kernel. Explicit BF16 requests fail if native support is absent; only
   `dtype: auto` chooses FP16 on an older GPU. A preflight pass is not model-level
   accuracy, latency or ASR-worker validation.

3. Prepare local assets on the Linux machine. For the same compact Qwen model as
   the working Mac demo, use this separate model selection:

   ```bash
   export HF_HOME="$PWD/assets/hf-cache"
   uv run --extra models python -m script.prepare_pocket --preset-only
   uv run python -m script.prepare_assets --config configs/local.yaml \
     --config configs/linux-cuda.yaml --config configs/demo-linux-cuda.yaml \
     --config configs/resolved-pocket.yaml --download --local assets/pocket \
     --output assets/linux-demo-manifest.json \
     --overlay configs/resolved-linux-demo-assets.yaml
   ```

   `demo-linux-cuda.yaml` explicitly selects `Qwen/Qwen2.5-0.5B-Instruct`, greedy
   decoding, a 64-token cap and PyTorch SDPA attention. It does not silently replace
   the LFM3 profile. Omit that overlay when intentionally testing the original
   LFM3 model; its previously observed quality issues remain unresolved. Rebuild
   manifests when copying assets between hosts; exported absolute Mac paths are
   not portable to Linux.

4. Build a reviewed pinned Moshi worker with CUDA support. The local CUDA toolkit
   must include the tools required to compile Candle's CUDA kernels:

   ```bash
   cargo install --git https://github.com/kyutai-labs/moshi \
     --rev e6a55d2722a65870ef52a6c9f6ecfc0e90f38362 \
     --locked --features cuda moshi-server
   moshi-server worker --addr 127.0.0.1 \
     --config /absolute/path/to/reviewed-worker.toml
   ```

   Use the matching pinned Candle model/tokenizer/Mimi files. In the reviewed
   `[modules.asr]` TOML set `batch_size = 1` and `dtype_override = "f16"` as an
   initial low-memory profile. Do **not** pass `--cpu` for CUDA. Changing
   `models.asr.device` in the app does not move an already running worker.
   Upstream can choose CPU when built without an accelerator; build flags and
   a successful WebSocket connection alone must not be treated as proof of GPU
   execution. Verify the worker's GPU process/memory with `nvidia-smi` while
   processing audio. The app marks ASR device placement as externally configured
   and unverified. Owned commands containing `--cpu` with an accelerator setting
   fail configuration validation.

   This is the source revision used for the earlier Mac trial; its
   [Cargo feature definition](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/rust/moshi-server/Cargo.toml)
   declares the CUDA backend. The Linux CUDA worker build itself remains untested.

   To choose a physical GPU, set `CUDA_VISIBLE_DEVICES` in the relevant process's
   environment before starting it. `cuda:0` is the first **visible** GPU in the
   Python process. The external worker has its own environment and GPU numbering;
   PyTorch cannot move or verify it. Separate ASR and Python GPUs/hosts if shared
   GPU contention or memory pressure is excessive.

5. Set the matching worker credential and start the browser demo:

   ```bash
   export KYUTAI_API_KEY=your-local-worker-token
   uv run --extra ui --extra models python inference.py --ui \
     --config configs/local.yaml --config configs/linux-cuda.yaml \
     --config configs/demo-linux-cuda.yaml --config configs/resolved-pocket.yaml \
     --config configs/resolved-linux-demo-assets.yaml --config configs/browser.yaml
   ```

   Append `--config configs/linux-cuda-tts.yaml` to run Pocket on CUDA as well.
   The LLM accepts explicit indices such as `--set models.llm.device=cuda:1`.
   Pinned Pocket 1.1.1 loses device indices in some internal allocations: it
   supports logical `cuda:0` only and rejects other indices. Use
   `CUDA_VISIBLE_DEVICES` to select its physical GPU before starting Python. The server
   detects CUDA availability and recommends an overlay, but does not silently
   switch devices or download different models. Loaded LLM/TTS device and resolved
   LLM precision appear in the page and `model_ready` trace events. ASR retains a
   worker-setting label. Trace memory counters cover each selected Python CUDA
   device, including TTS-only placement; they exclude the external worker.

Run `script.smoke asr --file ...`, `script.smoke llm` and `script.smoke tts` with
the **same overlays** as inference before reporting real-model acceptance. TTS
smoke output includes audio duration and real-time factor (generation time divided
by output duration; below 1 is faster than real time). Compare CPU/CUDA with the
same text, voice, seed, concurrent workload and several warm runs; also compare
the browser's end-to-end p95, not just isolated TTS throughput. Run the 30-second
live test, speak during playback, interrupt, and inspect capture gaps, stale audio,
runtime faults and each process's VRAM. No fixed VRAM footprint or speedup is
promised. Qwen and Pocket CUDA streaming were exercised on an RTX 4060; the
[implementation log](../docs/implementation-log.md) records the limited CPU/CUDA
comparison. Real ASR GPU execution and a physical Linux microphone conversation
remain unverified.

### macOS / MacBook (Apple Silicon)

The existing `local.yaml` profile selects CUDA for the LLM. Apply the explicit
`configs/macos.yaml` CPU overlay **after** it and the resolved asset overlays.
It retains the same recognizer, LLM and Pocket TTS; the LLM runs float32 on CPU,
Pocket and acoustic features run on CPU. Real-time performance and available
memory must be checked on the particular MacBook. The current model lock includes
Apple Silicon PyTorch wheels for macOS 14+; Intel Macs can run the mock/browser
demo, but the locked model extra does not provide Intel macOS PyTorch wheels.
Intel real-model use needs a separately resolved compatible model environment.

1. Install Python 3.12 and uv, then prepare local assets explicitly (downloads):

   ```bash
   uv sync --locked --extra ui --extra models
   uv run --extra models python -m script.prepare_pocket
   uv run python -m script.prepare_assets \
     --config configs/local.yaml --config configs/resolved-pocket.yaml \
     --config configs/macos.yaml --download --local assets/pocket
   ```

   If you only need the built-in Alba voice, use
   `uv run --extra models python -m script.prepare_pocket --preset-only` instead.
   This explicitly selects Kyutai's public preset-only weights and excludes the
   gated voice-cloning checkpoint. Default preparation fails if upstream
   substitutes a different checkpoint; runtime also rejects substitution.

2. Build the same Rust/Candle `moshi-server` from a reviewed, immutable upstream
   Moshi commit, **without CUDA features**, using Rust and Xcode command-line tools:

   ```bash
   cargo install --git https://github.com/kyutai-labs/moshi \
     --rev <reviewed-40-character-commit> --locked moshi-server
   moshi-server worker --cpu --addr 127.0.0.1 \
     --config /absolute/path/to/reviewed-worker.toml
   ```

   Prepare the worker TOML as in the root README: `batch_size=1`, matching pinned
   model/tokenizer/Mimi files and an authorized local token. Record that TOML,
   Cargo.lock and source revision in the asset manifest for reproducible runs.
   `models.asr.device: cpu` describes the worker; it does **not** configure an
   external process. The worker's `--cpu` flag is required for this CPU profile.
   Metal builds are an upstream option, but require separate target validation;
   this baseline does not claim Metal/MPS model compatibility.

3. In another terminal, set the matching worker credential and launch:

   ```bash
   export KYUTAI_API_KEY=your-local-worker-token
   uv run --extra ui --extra models python inference.py --ui \
     --config configs/local.yaml --config configs/resolved-pocket.yaml \
     --config configs/resolved-assets.yaml --config configs/macos.yaml \
     --config configs/browser.yaml
   ```

   Open http://127.0.0.1:8765, check the input device, Stop the local check, then
   select **Live microphone → Start session**. Wait for **Listening · speak
   naturally** before speaking: capture is connected to ASR only once specialists
   are ready. Input remains connected during playback and output interruption.

Run the explicit `script.smoke` ASR/LLM/TTS checks in the root README with
`--config configs/macos.yaml` appended before reporting real-model acceptance.
Browser capture does not need PortAudio or the `audio` extra. For native CLI
`--mic`, install PortAudio and `--extra audio` separately.

The CPU worker flag and Metal build option are documented in the upstream
[worker arguments](https://github.com/kyutai-labs/moshi/blob/main/rust/moshi-server/src/main.rs)
and [Cargo features](https://github.com/kyutai-labs/moshi/blob/main/rust/moshi-server/Cargo.toml).
Pocket's CPU support is described in its
[upstream README](https://github.com/kyutai-labs/pocket-tts).

### Smaller real demo on a 16 GB Mac

`configs/macos-metal.yaml` explicitly selects ASR Metal and LLM MPS/float16,
with Pocket/acoustic features on CPU. Build the pinned Rust worker with
`--features metal`, set `dtype_override = "f16"` in its `[modules.asr]` TOML,
and start it **without** `--cpu`. The app's `metal` label describes that worker.
MPS availability is checked before LLM loading; unsupported operations fail.

For a small, separately labelled real speech demo, apply `configs/demo-macos.yaml`
to select **Qwen/Qwen2.5-0.5B-Instruct** explicitly. It uses the same real ASR/TTS
and engine, and is not an LFM3 benchmark. Prepare a separate asset manifest:

```bash
uv run --extra models python -m script.prepare_pocket --preset-only
uv run python -m script.prepare_assets --config configs/local.yaml \
  --config configs/macos-metal.yaml --config configs/demo-macos.yaml \
  --config configs/resolved-pocket.yaml --download --local assets/pocket \
  --output assets/demo-manifest.json --overlay configs/resolved-demo-assets.yaml
uv run --extra ui --extra models python inference.py --ui \
  --config configs/local.yaml --config configs/macos-metal.yaml \
  --config configs/demo-macos.yaml --config configs/resolved-pocket.yaml \
  --config configs/resolved-demo-assets.yaml --config configs/browser.yaml
```

Set the matching `KYUTAI_API_KEY` and worker URL for your local worker. Source
revisions, worker TOML/Cargo.lock and additional local files should be included
in the manifest as described above. The live validation results and limitations
for these profiles are recorded in `docs/implementation-log.md`.

The server binds to loopback. Microphone/worklet APIs require localhost or HTTPS.
This is a local testing tool, without remote deployment/authentication features.
After changing `uv.lock`, regenerate existing asset manifests before real runs.

## What to inspect

- **ASR:** incoming incremental transcript and configured recognizer identity.
- **LLM:** streamed speculative text, generation IDs, and deterministic rule actions.
- **TTS:** confirmed played complete phrases, queue depth, and rendered audio energy.
- **Silence rule:** the demo applies the selected minimum silence to both ordinary
  and semantic-VAD endpoint paths. Explicit floor instructions can require longer
  waits. The control is a rule parameter, not a trained conversational behavior.
- **Interrupt output:** invalidates the current response and flushes queued browser
  output while keeping microphone capture and recognition active. **Stop** ends
  the whole session and releases the microphone/audio context.
- **Timeline:** the most recent 100 significant events. Server traces retain the
  complete event stream under the run directory.
- **Download session summary:** exports the displayed timing summaries and trace
  path. Raw microphone audio is not retained.

## Timing definitions

| Measurement | Boundaries |
|---|---|
| ASR first partial | First server-accepted capture packet to first available ASR word; initial user silence is included |
| LLM first text | Draft/revise request to first available streamed text |
| TTS first PCM | Phrase commitment to first decoded PCM chunk; queue/network playback wait is excluded |
| Response playback ACK | Last active acoustic capture-frame end to first received browser render acknowledgement for that generation |
| Rule compute | Server rule-tick computation; displayed with session p50/p95 |
| Within-phrase playback gap | Gap between consecutive packets' browser render frames in the same phrase; intentional pauses and phrase boundaries are excluded |

Timing cards inside **Session details** show the latest sample; the distribution table shows p50/p95 of up to
256 samples per measurement. Server intervals use a monotonic clock. The browser
uses AudioContext output timestamps where available, with a latency estimate
fallback, to send ACKs after the reported render boundary. Playback ACK timing
includes the return network trip. It does not establish physical speaker latency
or what a human heard. No unsynchronized browser timestamp is subtracted from a
server timestamp. Mock times are infrastructure measurements only.

## Transport and cancellation

The browser sends version-1 JSON messages over `/ws`. PCM is explicit float32
little-endian encoded as base64; it favors inspectability for this single-user
demo. A microphone packet includes `seq`, `capture_sample`, and exactly one
negotiated frame. Actual AudioContext sample rate is negotiated; the server
resamples continuously to 24 kHz and checks capture continuity.

Audio output includes `gen_id`, segment/sequence identifiers and source sample
count. A bounded AudioWorklet queue renders packets and reports each completed
packet. With the negotiated consumption-receipt extension, worklet consumption
returns buffer credit immediately; a separate ordered output-timestamp ACK
confirms played history later. Audio waiting for that confirmation remains tracked
and prevents early response completion. Device output latency therefore does not
stall the bounded worklet queue. Legacy clients can combine the two receipts.
The adapter rejects fabricated, duplicate or out-of-order receipts and bounds
both unconsumed PCM and packets awaiting confirmation. Priority pause/resume/flush controls preserve
capture; stale PCM is rejected on both server and browser sides. On flush, the
browser first completes pending render ACKs and then confirms the generation
boundary. Discarded audio never becomes conversation history. Device-rendered
samples cannot be recalled.

The interactive demo commits bounded natural phrases of up to approximately
12 words, preferring punctuation. Restarting Pocket synthesis every two words
adds repeated phrase-final pauses even when the CPU generates faster than real
time. The draft window targets 12 complete words, with room for an unfinished
word and a 256-byte backpressure threshold; the audio queue
remains capped at 240 ms and speculative TTS stays disabled. Explicit research
profiles keep their configured text-lead limits. After updating the runtime,
restart the Python server and reload the browser to use the new receipt protocol.
On Stop, adapter workers are joined before session model/voice references are
released. The server then collects finished-session objects and returns unused
CUDA/MLX allocator blocks; driver/context memory may remain in the process.

### Interruptions and corrected questions

When speech interrupts an answer, sustained activity pauses playback after the
configured interruption grace (160 ms by default), with a 40 ms gain fade.
Brief overlaps can pass without a pause; a recognized stop cancels immediately. An acoustic
takeover timeout cancels stale output and **waits for new recognized text**;
it does not regenerate the previous query. Once ASR supplies the correction,
the controller cancels any outdated response and drafts against the updated
user message. This also applies if recognition arrives after a pause timeout or
while synthesis is still starting. For example, after asking about India's
capital, saying “Sorry, I mean England” should lead to a London answer.

Interruption status is structured internal metadata with generation/sample IDs,
not an assistant utterance. It is excluded from model prompts and spoken history;
a streaming guard also removes reserved marker tokens split across LLM chunks.
Late playback confirmations stay with the earlier response, before the newer
user message. Only complete, confirmed played phrases become assistant dialogue.
The timeline shows Output stopped / Waiting for the new utterance, and the ASR
badge shows RECOGNIZING while waiting for the correction.

Whisper remains phrase buffered: its new words arrive after the user's pause and
decoding. Nemotron provides incremental words with the progress checks described
above. Neither recognizer returns corrected text at acoustic onset.
Misrecognized country names or speaker echo can
still affect the answer. Inspect the transcript, and use headphones for overlap
tests. The corrected runtime does not hide ASR errors or mute capture during output.

Malformed frames, capture gaps, queue overload, absent playback acknowledgements,
model failures and cross-origin browser WebSocket requests fail explicitly.
`/api/status` exposes provider identities, configured devices, detected host
information and setup guidance for the demo, never secrets. Its microphone flag
means the configured ASR accepts capture, not that weights, auth or hardware have
already been validated. `/setup` serves this guide without loading model weights.

### Latency and session context

The top right of the conversation workspace shows **Speech end → first audio**,
with speech-onset latency and ASR/LLM/TTS stage timings underneath. In microphone
mode the main measurement uses a single browser clock: capture-frame arrival
timestamps, mapped through the input sample-rate conversion, to receipt of the
first audio packet for that response. It includes transport, recognition,
context settling, floor rules, generation, synthesis and packetization. Capture
delivery and acoustic activity detection make it an estimate; it is not a
physical microphone-to-speaker measurement. Device playback latency is additional.
Stages overlap and their latest values need not belong to the same turn, so they
must not be added together. No raw audio is retained for this display.

Before a browser measurement is available, and in scripted mode, the readout says
**Server TTS ready · estimate**. That measurement uses the server's input-frame
availability and first TTS PCM timestamps, excluding outbound transport, browser
queues and device playback. Each response freezes its original input timing;
later user speech cannot change an older response's latency. Speech onset uses
the existing energy detector, not word alignment or semantic VAD. Initial silence
is excluded from the ASR first-word metric on each detected input turn.

A session stays open until **Stop**, including after a scripted fixture finishes.
Use **Next scripted turn** to run another fixture on the same engine and history.
Live microphone sessions continue accepting follow-ups without a restart. The
default session limit is Until Stop; selecting the optional 30-second test still
ends a session automatically. Pause holds assistant output and retains context.

Every LLM request includes the system instructions, prior user speech, confirmed
complete assistant phrases and the latest request. Drafts and unheard text never
become assistant dialogue. Stable history IDs reconcile late playback and
punctuation updates; `conversation` events in `events.jsonl` form an append-only
session journal (latest event per entry ID wins; order by generation, then ID).
The session summary also contains the displayed conversation and prompt-budget
information. Starting a new session creates fresh history and fresh model state.

Long conversations have explicit limits. The runtime retains 64 recent history
entries; the browser retains up to 2,048 entries / 1 MiB of text. The complete
journal remains in the local trace. Hugging Face and MLX use their actual chat
templates to fit the configured context limit, reserve the requested output
tokens and remove whole oldest exchanges only when necessary. The system and
latest request are always retained; an oversized latest request fails explicitly.
The UI reports when older context is excluded. There is no extra summarizer call
or cross-request hybrid-cache reuse; audio processing and playback continue
independently of prompt preparation. These limits trade unlimited model recall
for predictable memory use and request latency.

## Checks

```bash
uv run --extra ui pytest
node --test --test-isolation=none ui/tests/audio.test.js
uv run ruff check .
uv run ruff format --check .
```

The Python suite tests HTTP assets, OS/device metadata, end-to-end WebSocket mock flow,
packet validation, playback credits, ordered ACKs, cross-origin rejection and
fresh-session reconnect. A synthetic Kyutai socket checks microphone forwarding
through the real adapter during playback; it does not measure recognition quality.
JavaScript tests check OS/permission guidance, device constraints, PCM encoding, streaming resampler
continuity, exact capture frames and playback pause/flush/render behavior. Browser
QA uses the actual page/worklets; see the appended implementation log for results.

Primary API references: [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/),
[AudioWorklet processing](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process),
and [AudioContext output timestamps](https://developer.mozilla.org/en-US/docs/Web/API/AudioContext/getOutputTimestamp).
