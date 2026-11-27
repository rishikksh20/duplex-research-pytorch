# Streaming and rule-based orchestration demo

This local test harness uses the **same `core.duplex.DuplexEngine` and frozen
specialist adapters as CLI inference**. `core/policy/rules.py` makes deterministic
decisions; no trained conversational controller, SFT, RL or policy checkpoint is
loaded. The UI has no Node build or external asset dependencies.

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
and opens real-model setup guidance. The default `--ui` command runs scripted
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

Top cards show the latest sample; the distribution table shows p50/p95 of up to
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
packet. The Python playback adapter releases audio credits and updates history
only after validating an ordered, transmitted-packet ACK. It rejects fabricated,
duplicate or out-of-order ACKs. Priority pause/resume/flush controls preserve
capture; stale PCM is rejected on both server and browser sides. On flush, the
browser first completes pending render ACKs and then confirms the generation
boundary. Discarded audio never becomes conversation history. Device-rendered
samples cannot be recalled.

Malformed frames, capture gaps, queue overload, absent playback acknowledgements,
model failures and cross-origin browser WebSocket requests fail explicitly.
`/api/status` exposes provider identities, configured devices, detected host
information and setup guidance for the demo, never secrets. Its microphone flag
means the configured ASR accepts capture, not that weights, auth or hardware have
already been validated. `/setup` serves this guide without loading model weights.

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
