# Stage 1 — Specialist models & streaming runtime

> ADSD v2 · Revised 27 November 2026 · Implementation backlog and technical guide

[Stage 1](Stage_01_Specialist_Models_and_Runtime.md) | [Stage 2](Stage_02_Duplex_Policy_and_Learning.md) | [Stage 3](Stage_03_RL_Training_Benchmark_Deployment.md) | [Stage 4](Stage_04_Advanced_Strategies.md)

Build a frozen, interchangeable ASR–LLM–TTS cascade with a common clock and reversible speech commitment.

## 1. Scope and architecture

Deliverable: a continuously listening and speaking runtime, initially driven by deterministic rules, with traceable events and replaceable model adapters. No specialist training in this stage. The implementation tasks below are specifications, not a claim that models have been downloaded or tested.

### Architecture and rationale

Microphone → echo cancellation → streaming ASR + two-channel acoustic encoder → shared timeline → asynchronous LLM draft → emission gate → TTS → cancellable client playback. Actual playout and user audio feed the acoustic encoder and policy. Every component runs independently; VAD is an input feature, not a gate that shuts off ASR.

Duo [1] uses time-aligned streams and independent text-emission decisions. DSM [2] aligns audio and text with asymmetric delays. DuplexCascade [3] demonstrates a streaming cascade using micro-turns. Our adaptation moves the emission policy outside the LLM, and uses wall-clock timestamps rather than a new multimodal vocabulary. This is not an exact reproduction of any of those systems.

### Agile implementation backlog

Each story is independently testable. Implement in dependency order; check off only after its acceptance criteria pass. All stories are proposed work, not completed implementation.

### S1.1 — Configuration and assets
**Depends on:** —  
**User story:** As an ADSD engineer, I want to implement configuration and assets so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Implement typed YAML overlays, asset hashes, provider registry and dependency lock.
- [ ] **Acceptance criteria:** Unknown config keys fail; all model and code revisions resolve; model paths and secrets are external to Git.

### S1.2 — Kyutai STT adapter
**Depends on:** S1.1  
**User story:** As an ADSD engineer, I want to implement kyutai stt adapter so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Launch Rust worker; implement MessagePack transport, 24 kHz resampling, 80 ms aggregation, semantic VAD, word alignment and capability checks.
- [ ] **Acceptance criteria:** File and mic smoke tests pass; Step/Word/EndWord handled; no capture frames silently discarded; timestamps and VAD validity logged.

### S1.3 — Acoustic features and specialists
**Depends on:** S1.1  
**User story:** As an ADSD engineer, I want to implement acoustic features and specialists so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Integrate VAP, fast VAD, LFM and Pocket TTS independently; measure throughput and resource use.
- [ ] **Acceptance criteria:** Each backend has mock and real smoke tests; CPU/GPU budgets recorded; language/profile mismatch fails or warns explicitly.

### S1.4 — Timeline and delayed scheduler
**Depends on:** S1.2, S1.3  
**User story:** As an ADSD engineer, I want to implement timeline and delayed scheduler so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Single-writer state, generation IDs, draft/commit/playback, end-of-turn speculation and guarded ASR flush.
- [ ] **Acceptance criteria:** A late stale chunk never plays; no future features leak; speech continues to reach ASR during assistant output; flush can be disabled.

### S1.5 — Heuristic live baseline
**Depends on:** S1.4  
**User story:** As an ADSD engineer, I want to implement heuristic live baseline so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Implement rules, event replay and local mic/playback test; export versioned traces.
- [ ] **Acceptance criteria:** Overlap, backchannel, hesitation, cancellation, reconnect and queue overload fixtures pass; p50/p95 and memory baseline recorded.

## Non-negotiable invariants

Microphone ingestion never stops while the assistant speaks. Only played speech becomes dialogue history. Stale generations cannot enter playback. Drafting must not execute side-effectful tools. Queue and cache sizes are bounded. An emergency stop overrides learned decisions.

## 2. Specialist model selection

### Initial profile: English-first, local, single GPU

**ASR — `kyutai/stt-1b-en_fr` (default).** Native DSM streaming decoder; English/French, 24 kHz mono, 12.5 Hz model clock, nominal 500 ms transcript delay. Use the official Rust/Candle server for semantic VAD, with its matching `kyutai/stt-1b-en_fr-candle` asset repository [4,9–11]. The PyTorch checkpoint is useful for research and file smoke tests; do not assume semantic VAD is exposed through every backend. Zipformer remains an optional CPU fallback (different feature availability, latency and sample rate); Hindi/Hinglish accuracy is not guaranteed by this checkpoint.

Semantic VAD predicts a pause/end-of-turn probability rather than merely current speech activity. Keep fast VAD for onset and VAP for two-channel overlap cues. Use all of them as features, not mandatory gating of microphone capture.

Acoustic encoder — frozen Voice Activity Projection (VAP), dual-channel user and played assistant audio. Start with the published real-time implementation and matching CPC/VAP checkpoints; predict future speech activity, not semantic intent. If it misses the 80 ms deadline, run it at a lower frequency and expose feature age. A CPU energy/VAD/pitch baseline must always work. [5]

LLM — LiquidAI/LFM3-1.7B, instruction-tuned text model, initially BF16 on GPU using a pinned compatible Transformers or vLLM build. Supports normal text prompts and streaming output through the serving adapter. No audio input required. Prefer quantization only after latency and semantic regression tests. LFM3 has hybrid state; do not assume an attention-only cache rollback. Its model card uses custom code and the LFM license. [6]

TTS — Kyutai Pocket TTS CPU baseline, speech chunks from generate_audio_stream. It accepts a complete text segment per call; this is audio-output streaming, not necessarily incremental text-input streaming. Chunk by safe phrase and measure boundary quality. Alternative: Kyutai DSM streaming TTS for incremental text input. [2,7]

Transport — local browser WebSocket for first integration, then WebRTC/LiveKit if network jitter and echo cancellation demand it. Browser AEC is a best-effort first baseline; do not assume it removes all assistant leakage.

### Decision gates

- If Kyutai ASR and the LLM contend for GPU time, reduce ASR batch size/context where supported, use a separate GPU/host, quantize/offload the LLM after validation, or switch to the explicitly labelled Zipformer fallback. Measure CPU TTS/VAP contention separately.
- If text-only semantics miss acoustically grounded requests, test LFM3-Audio-2B in Stage 4. LFM3-VL-2B is not needed for audio-only interactions.
- Verify every model's license, language coverage and availability. No model license or commercial permission is inferred from open weights.
### Hardware budget

Start with a 4k context cap, one session, GPU Kyutai ASR + GPU LLM, CPU TTS/VAP. BF16 weights alone for 1.7B parameters are about 3.4 GB; runtime, cache and activations add memory. Kyutai 1B BF16 weight arithmetic is about 2 GB before codec, cache, runtime and allocation overhead; actual Rust precision and memory must be measured. Start with batch size 1. On an 8 GB GPU this combination may not fit or may miss latency deadlines; profile a separate ASR host or quantized/CPU LLM before attempting co-residency. Measure peak CPU RSS, GPU allocation, and contention on the actual machine; never promise a fixed VRAM footprint.

## 3. Shared configuration contract

Use typed Pydantic settings, YAML overlays and CLI overrides. Unknown keys fail validation. Keep provider-specific configuration under adapters, no model IDs in runtime logic. Persist fully resolved configuration with every trace/checkpoint.

```yaml
schema_version: 2
seed: 42
runtime: {audio_ms: 20, policy_ms: 80, max_sessions: 1}
audio: {wire_hz: 24000, acoustic_hz: 16000, aec: browser}
models:
  asr:
    provider: kyutai_rust
    id: kyutai/stt-1b-en_fr
    artifact: kyutai/stt-1b-en_fr-candle
    revision: null
    device: cuda
    url: ws://127.0.0.1:8080/api/asr-streaming
    api_key_env: KYUTAI_API_KEY
    sample_rate: 24000
    frame_ms: 80
    nominal_delay_ms: 500
    semantic_vad: {enabled: true, head_index: 2, threshold: 0.5}
    flush: {enabled: false, mode: marker_drain, timeout_ms: 1000}
    fallback: null  # explicit profile, never silently switch
  acoustic: {provider: vap, device: cpu, checkpoint: assets/vap.pt,
             update_ms: 80, fast_vad: true}
  llm: {provider: hf, id: LiquidAI/LFM3-1.7B, device: cuda,
        dtype: bfloat16, context: 4096, temperature: 0.2, revision: null}
  tts: {provider: pocket, device: cpu, voice: alba, revision: null}
buffers: {draft_tokens: 24, text_lead_ms: 800,
          audio_target_ms: 120, audio_max_ms: 240}
scheduler: {min_update_ms: 240, speculate: true,
            speculative_tts: false, max_revisions: 4}
policy: {type: heuristic, feature_version: 2, checkpoint: null,
         fail_safe: heuristic}
transport: {type: websocket, host: 127.0.0.1, port: 8765}
logging: {trace_dir: runs, save_audio: false}
```

The application YAML is a proposed schema, not the upstream TOML. Resolve model-specific settings at startup; treat nominal delay as metadata rather than a second imposed delay. Validate 24 kHz × 80 ms = 1,920 samples; capture frames are 480 samples at 24 kHz, four per ASR frame. A persistent resampler feeds the 16 kHz acoustic branch separately.

Values are initial tuning hypotheses. Resolve null revisions to immutable commits in the asset manifest before reproducible runs. Store package versions, driver, asset checksums, license URLs and model revision; use offline mode after download. Separate dev, replay, GPU and deployment overlays. Validate audio_max_ms >= audio_target_ms, policy_ms % audio_ms == 0, and device/provider compatibility.

### Repository contract

```text
configs/  assets/  runs/  tests/  ui/
duplex/models/{asr,acoustic,llm,tts,registry}.py
duplex/runtime/{events,state,scheduler,buffers,engine}.py
duplex/data/{manifest,preprocess,dataset}.py
duplex/policy/{network,actions,losses}.py
duplex/rl/{env,verifier,rollout,grpo,ppo,train}.py
duplex/eval/{bench,metrics,sweep}.py
duplex/server/{app,protocol}.py
```

Proposed command interface: python -m duplex.<module> --config configs/local.yaml. Implement these entrypoints in the indicated stages; they are not preexisting commands.

## 4. Model fetch and adapter tasks

### S1.1–S1.3: install and verify

Use Python 3.12 for the upstream client scripts; lock Python and Rust dependencies after smoke tests. Install CUDA PyTorch appropriate for the host. Commands below are upstream-aligned bootstrap examples, not executed here.

```bash
python -m venv .venv && source .venv/bin/activate
pip install moshi transformers accelerate huggingface_hub \
  msgpack websockets pocket-tts numpy scipy soundfile \
  pydantic pyyaml httpx fastapi uvicorn
hf download kyutai/stt-1b-en_fr --local-dir assets/kyutai-stt-pytorch
hf download kyutai/stt-1b-en_fr-candle --local-dir assets/kyutai-stt-candle
hf download LiquidAI/LFM3-1.7B --local-dir assets/lfm3
# Rust/CUDA toolchain and uv must be available.
git clone https://github.com/kyutai-labs/delayed-streams-modeling.git vendor/dsm
cd vendor/dsm
cargo install --features cuda moshi-server
# Copy upstream config; change batch_size to 1, local paths/auth/logging as needed.
cp configs/config-stt-en_fr-hf.toml configs/local-stt.toml
# edit configs/local-stt.toml before startup
moshi-server worker --config configs/local-stt.toml
# In a separate terminal from vendor/dsm:
uv run scripts/stt_from_mic_rust_server.py --show-vad
uv run scripts/stt_from_file_rust_server.py audio/bria.mp3
```

Pin Git commit, crate version and HF revisions for reproducible experiments. The upstream TOML uses Candle model, text tokenizer and Mimi codec files; change its `hf://` references to downloaded local paths only if supported by the pinned loader. Replace development auth token for remote deployment and configure log retention. Use official client examples [10,11] to confirm protocol compatibility. Optional PyTorch smoke test: `python -m moshi.run_inference --hf-repo kyutai/stt-1b-en_fr fixture.wav`. It does not establish semantic VAD support.

VAP-Realtime [5] supplies checkpoint instructions; pin CPC/VAP assets and validate channel layout. Pocket TTS uses its documented package API [7]. Review any remote custom model code before enabling it; persist resolved revisions and licenses. Download the optional Zipformer model only for a fallback profile.

## Interface: adapters must be session-isolated

```text
ASR.push(pcm24k, capture_sample) -> awaitable
ASR.events() -> async iterator[ASREvent]
ASR.request_flush(boundary_sample) -> awaitable[FlushResult]
ASR.finish() -> awaitable; ASR.reset() -> awaitable
Acoustic.update(user16k, played16k, t_ns) -> FeatureEvent
LLM.stream(messages, gen_id, max_tokens) -> async iterator
LLM.cancel(gen_id) -> awaitable
TTS.stream(phrase, gen_id, voice) -> async iterator
TTS.cancel(gen_id) -> awaitable
```

ASR events normalize incremental Word/EndWord and Step outputs into transcript, boundary timestamps, semantic VAD vector and observed timestamp. Track transcript/context revisions at the adapter level; do not invent partial hypotheses, token confidence or correction events when the backend does not provide them. LLM streams text, not reasoning hidden tokens. TTS yields PCM plus source segment ID and optional word alignment. For each provider, expose capabilities: incremental_text, cancel, word_alignment, prefix_cache and device. Use an adapter registry and mock implementations for tests. CPU inference belongs in bounded workers, not the asyncio event loop. Each session owns its ASR state, VAP ring buffer, LLM requests and playback cursor.

### Smoke tests

ASR: feed a fixture in 20 ms blocks and log first partial, revisions, final WER. VAP: paired channels and channel-swap test. LLM: first usable text, tokens/s, abort. TTS: first PCM, sample rate, real-time factor, abort and phrase quality. All: cold/warm timings, hashes and memory.

## 5. Adapter examples and stream handling

### Streaming ASR: Kyutai Rust adapter

Reference protocol [10,11]: binary MessagePack over `/api/asr-streaming`; send float PCM in `Audio` messages, consume `Word`, `EndWord`, `Step` and `Marker` messages. `Step.prs` contains pause-prediction scores; the official mic example uses index 2 (2 s horizon) and threshold 0.5. Store the whole vector (0.5, 1, 2, 3 s horizons in that example), with validity and age. Horizon is not an instruction to wait that long. Check shape and meaning against the pinned server before enabling the feature.

```python
# Illustrative adapter core: caller owns socket, queues, aggregation and lifecycle.
import time
import msgpack
import numpy as np


async def send_frame(ws, pcm):
    pcm = np.asarray(pcm, dtype=np.float32)
    assert pcm.shape == (1920,)
    await ws.send(msgpack.packb({"type": "Audio", "pcm": pcm.tolist()}, use_single_float=True))


async def receive_events(ws, publish):
    async for raw in ws:
        msg = msgpack.unpackb(raw, raw=False)
        observed_ns = time.monotonic_ns()
        kind = msg.get("type")
        if kind == "Step":
            await publish("semantic_vad", msg, observed_ns)
        elif kind in {"Word", "EndWord", "Marker"}:
            await publish(kind.lower(), msg, observed_ns)
```

Open the socket with `websockets.connect(url, additional_headers={"kyutai-api-key": token})` using a compatible pinned websockets version. Run send and receive concurrently. Preserve every actual input sample, aggregate four 20 ms frames, and map upstream stream-relative timestamps to session sample indices (account for any prefix, restart or virtual padding). Upstream word timestamps already reflect its alignment; do not subtract 500 ms twice. `EndWord` closes the word span, not the conversation. `Step` is not a final transcript. Use separate `observed_ns` for what the policy knew at decision time. Queue overflow is a logged fault, not permission to discard arbitrary speech.

### Guarded flush / transcript watermark

Kyutai's documented time-warp technique [9] accelerates final delayed text using faster-than-real-time server processing. The file client [10] demonstrates markers and padding to drain a completed recording; this is not proof that an arbitrary live stream can be padded and resumed without effects. Start with `flush.enabled: false`; implement the exact live flush behavior from pinned Unmute code [12] and gate it on a tested backend capability. A candidate boundary comes from semantic VAD plus acoustic evidence; never close microphone ingestion.

- Track capture, server-consumed, transcript and marker watermarks separately. A marker response is a protocol boundary, not a guarantee of perfect recognition.
- If live flush requires virtual silence, use a verified segment/fork strategy or explicitly track and reconcile the virtual sample offset; continue capturing real audio into a lossless bounded ring. New speech revokes the candidate end-of-turn and invalidates related drafts as needed. Never insert artificial silence over real audio or backdate availability.
- On timeout, use normal delayed decoding and keep listening. Do not repeatedly reset the ASR at every pause. On disconnect, create a new stream epoch and log any gap; do not pretend continuous state was preserved.
- Benchmark flush on/off with identical audio, checking tail-word WER, first audible response, virtual/capture timestamp mapping, resumed speech and GPU contention. Enable only if tail completeness and actual latency improve.

At 4× processing rate a 500 ms tail may take approximately 125 ms to process (upstream example), not including network, queue, detection and other pipeline delays. A local server that cannot run faster than real time will not achieve that result.

## LLM adapter

Use AutoTokenizer/AutoModelForCausalLM with the card's chat template. In-process streaming: TextIteratorStreamer plus a generation thread and stopping criteria linked to cancellation. The thread must exit before reusing mutable cache; propagate exceptions, impose a timeout and cap tokens. Alternatively use vLLM's OpenAI-compatible streaming endpoint; close/abort the request and verify server-side compute cancellation. Always recheck generation IDs on receipt. [6]

### TTS adapter

```python
from pocket_tts import TTSModel

m = TTSModel.load_model()
voice = m.get_state_for_audio_prompt(voice_reference)
for chunk in m.generate_audio_stream(voice, phrase):
    if cancelled(gen_id):
        break
    publish_pcm(gen_id, chunk.detach().cpu().numpy())
```

Run synthesis in a bounded worker. This snippet shows output streaming, not a complete cancellation API; stop consuming, invalidate the generation and verify producer teardown. Use the model's reported sample rate; resample statefully to wire_hz. Avoid resetting voice state or overlapping phonemes blindly; listen for seams. [7]

### Acoustic adapter

Feed synchronized, recent user and actual-played assistant samples to VAP; do not feed generated but unplayed speech. Record feature age and missingness. An acoustic model cannot distinguish every acknowledgement from a correction: fuse with ASR and context in Stage 2.

## 6. The delayed-stream scheduler

Use monotonic time for arrival, audio sample indices for capture/playout and an 80 ms policy snapshot. Store capture time AND available time; only events with available_time <= policy tick enter its observation. TTS frames can use 20 ms packets regardless of codec native framing. Resampling must retain sample counters; client/server clocks need an offset estimate or sample-index mapping.

### State and lifecycle

Maintain user transcript revision, context_version, generation_id, draft phrases, submitted segments, audio ranges and acknowledged played prefix. A single event-loop reducer mutates state. Workers publish immutable events. On new relevant context, invalidate generation ID and cancel old producers; on yield, flush client and server audio, retain only confirmed played prefix. Pause freezes local playout; resume only if context remains valid. If alignment is unavailable, use confirmed complete segments plus an explicit interrupted marker, not guessed word offsets.

```python
async def policy_tick(state, policy, dispatcher):
    obs = state.snapshot()  # causal, immutable
    action = policy(obs)
    await dispatcher.enqueue(action)  # bounded, nonblocking


# Dispatcher precedence:
# emergency stop > yield > pause > revise > emit > resume
# Enforce action masks, generation IDs and buffer watermarks.
# Worker results are reduced on the single-writer loop.
```

Speculate after stable meaningful partials, not every token; debounce 240 ms and cap generation. Emission is separate from drafting. Commit only syntactically/semantically safe phrase boundaries; allow short acknowledgements while listening. Use 320–800 ms lead as an experiment, measured in estimated spoken duration, not token count alone. Keep client queue small; flush commands need priority over PCM. No fixed wait on every phrase. TTS starvation triggers pause/fallback, not runaway buffering.

#### Example timeline (illustrative)

| Wall time | Input / ASR | Controller / output |
|---:|---|---|
| 0–800 ms | User speaking; continuous capture | LISTEN; fast acoustic signals available |
| 800–1360 ms | Delayed words arrive | DRAFT on meaningful stable prefix, hold audio |
| 1600 ms | Semantic VAD indicates potential completion | Evaluate floor, optional guarded drain |
| 1760 ms | Tail text available in this example | Validate draft against context, EMIT |
| 2080 ms | User says “wait” while audio plays | Fast pause; continue ASR; classify using available cues |
| 2560 ms | New transcript confirms correction | YIELD/REVISE, discard unplayed stale content |

Policy must not access later text at the earlier acoustic tick. Actual timings depend on the runtime.

## Stage 1 exit tests

- Continuous ASR receives every captured frame during assistant playback, including overlap.
- Cancellation test injects late chunks after yield; zero stale audio reaches client. Played prefix survives; unplayed suffix does not.
- Backchannel, correction, long hesitation, noise and slow LLM fixtures exercise independent loops.
- Profile p50/p95 first partial, draft, first PCM, audible onset, stop latency, queue depth and underruns. Measure end-to-end with client sample acknowledgements, not just server send time.
- Export versioned JSONL events plus normalized feature tensors for Stage 2; no raw audio retention without consent.
## 7. Research and implementation sources

Sources verified 27 November 2026. Bracketed identifiers refer to these sources; runtime decisions and defaults are proposed adaptations, not published results.

[1] Anders Thuesen. How we built Duo (26 Nov 2026). https://duplexio.ai/blog/how-we-built-duo/ — shared clock, emission factorization and decoupled tool processing. Blog describes a forthcoming preview, not a released baseline.

[2] Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling (2025). https://arxiv.org/abs/2509.08753 — delayed speech/text alignment. Code: https://github.com/kyutai-labs/delayed-streams-modeling

[3] DuplexCascade: Full-Duplex Speech-to-Speech Dialogue with VAD-Free Cascaded ASR-LLM-TTS Pipeline and Micro-Turn Optimization (2026). https://arxiv.org/abs/2603.09180 — micro-turn cascade. https://github.com/sbintuitions/DuplexCascade

[4] Kyutai STT model card: https://huggingface.co/kyutai/stt-1b-en_fr ; Rust/Candle assets: https://huggingface.co/kyutai/stt-1b-en_fr-candle. Optional fallback: https://github.com/k2-fsa/sherpa-onnx.

[5] Voice Activity Projection project. https://erikekstedt.github.io/VAP-pages/ ; real-time implementation https://github.com/inokoj/VAP-Realtime — two-channel prediction and checkpoint setup.

[6] Liquid AI. LFM3-1.7B model card (2026). https://huggingface.co/LiquidAI/LFM3-1.7B — model loading, serving and license. LFM3 overview: https://huggingface.co/blog/LiquidAI/lfm3

[7] Kyutai. Pocket TTS. https://github.com/kyutai-labs/pocket-tts ; https://kyutai-labs.github.io/pocket-tts/ — CPU-oriented chunked audio generation.

[8] RUBATO: Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can (2026). https://arxiv.org/abs/2610.14299 — independently paced reasoning and speech.

#[9] Kyutai STT project documentation, semantic VAD and flush trick: https://kyutai.org/stt/.

[10] Official Rust server config and file client: https://github.com/kyutai-labs/delayed-streams-modeling/blob/main/configs/config-stt-en_fr-hf.toml ; https://github.com/kyutai-labs/delayed-streams-modeling/blob/main/scripts/stt_from_file_rust_server.py.

[11] Official microphone client and VAD horizons: https://github.com/kyutai-labs/delayed-streams-modeling/blob/main/scripts/stt_from_mic_rust_server.py.

[12] Unmute (reference implementation, inspect pinned live flush path): https://github.com/kyutai-labs/unmute.

## Handoff to Stage 2

Deliver a frozen asset manifest, resolved configs, trace schema, replay fixtures, latency distributions, model adapters and a heuristic controller. The next stage must consume identical observations during training and live inference. No training run is required to pass Stage 1.

