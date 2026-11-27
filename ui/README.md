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
is disabled when the ASR provider is mock. Mixed profiles are labelled explicitly.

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
`/api/status` exposes provider identities for the demo, never secrets.

## Checks

```bash
uv run --extra ui pytest
node --test --test-isolation=none ui/tests/audio.test.js
uv run ruff check .
uv run ruff format --check .
```

The Python suite tests HTTP assets, metadata, end-to-end WebSocket mock flow,
packet validation, playback credits, ordered ACKs, cross-origin rejection and
fresh-session reconnect. JavaScript tests check PCM encoding, streaming resampler
continuity, exact capture frames and playback pause/flush/render behavior. Browser
QA uses the actual page/worklets; see the appended implementation log for results.

Primary API references: [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/),
[AudioWorklet processing](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process),
and [AudioContext output timestamps](https://developer.mozilla.org/en-US/docs/Web/API/AudioContext/getOutputTimestamp).
