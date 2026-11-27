# Stage 4 — Advanced strategies & multimodal variants

> ADSD v2 · Revised 27 November 2026 · Implementation backlog and technical guide

[Stage 1](Stage_01_Specialist_Models_and_Runtime.md) | [Stage 2](Stage_02_Duplex_Policy_and_Learning.md) | [Stage 3](Stage_03_RL_Training_Benchmark_Deployment.md) | [Stage 4](Stage_04_Advanced_Strategies.md)

Extend the validated cascade with audio-aware reasoning, stronger temporal modeling, speculative synthesis and optional model adaptation.

## 1. Research roadmap after the baseline

Do not replace the frozen text-only architecture until Stage 3 shows what actually limits it. The key scientific question is whether the loss of acoustic information, semantic revision cost or conversational control is the dominant bottleneck. Each proposed extension needs an ablation against the same baseline and a rollback path.

### Agile implementation backlog

Each story is independently testable. Implement in dependency order; check off only after its acceptance criteria pass. All stories are proposed work, not completed implementation.

### S4.1 — Audio-aware semantic model
**Depends on:** S3.5  
**User story:** As an ADSD engineer, I want to implement audio-aware semantic model so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Add LFM3-Audio-2B audio-in/text-out backend; retain Kyutai as parallel evidence and compare against text baseline.
- [ ] **Acceptance criteria:** Matched semantic/latency tests; causal audio windows; no unsupported concurrency claims.

### S4.2 — Audio output / native duplex probe
**Depends on:** S4.1  
**User story:** As an ADSD engineer, I want to implement audio output / native duplex probe so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Test native audio output and simultaneous ingestion; preserve external cancellable playback.
- [ ] **Acceptance criteria:** Capability matrix documents what is truly concurrent; measure stop latency; keep ASR for evaluation if needed.

### S4.3 — Speculative TTS and adaptive timing
**Depends on:** S3.5  
**User story:** As an ADSD engineer, I want to implement speculative tts and adaptive timing so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Add preparation head and bounded two-phase PCM commit; consider learned flush scheduling only with valid semantics.
- [ ] **Acceptance criteria:** No stale PCM or fabricated capture time; measurable latency/quality trade-off under overlap.

### S4.4 — Hierarchical policy and model adaptation
**Depends on:** S4.1  
**User story:** As an ADSD engineer, I want to implement hierarchical policy and model adaptation so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Fast acoustic reflex, slower semantic controller; optional LoRA and causal teacher distillation.
- [ ] **Acceptance criteria:** Compare frozen baseline with matched data; language/tool performance does not regress beyond agreed margin.

### S4.5 — Constrained RL and research ablations
**Depends on:** S4.2–S4.4 (as applicable)  
**User story:** As an ADSD engineer, I want to implement constrained rl and research ablations so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Evaluate architecture variants, cost constraints, uncertainty and real-user quality.
- [ ] **Acceptance criteria:** Report negative results and resource costs; retain simpler baseline unless measurable gains justify complexity.


## Candidate variants

A — text-only LFM3-1.7B, separate Kyutai STT 1B (Rust semantic VAD) and TTS, acoustic-semantic policy. Reference implementation.

B — audio-aware LFM3-Audio-2B in audio-input/text-output mode, external TTS and same policy. ASR remains useful for fast partial transcripts and logging; audio context can supplement text rather than replace it.

C — audio-input/output LFM3-Audio-2B, with external scheduling and cancellation, optional external ASR for control/metrics. Fewer specialist interfaces but harder speech alignment and cache management.

D — native duplex adaptation of an existing model using packed time-aligned streams and emission heads. Larger training project; only pursue after A–C are characterized.

LFM3-VL-2B is a vision model, not the audio choice. A vision branch is justified only for a task requiring camera or screen context. LFM3-Audio-2B has a causal audio encoder and streaming codec, but streaming input/prefill and output decoding are not proof of concurrent full-duplex generation. Its LiveASR example uses approximately 0.96 s chunks [1].

### Experimental principle

Keep the same action space, observation schema, playback contract, reward and evaluation set. Recalibrate feature normalization and retrain the policy if a provider changes feature distributions or timing. Compare acoustic grounding, turn latency, WER, semantic correctness, interruption timing, compute and memory. A more complex model is justified only if it improves a measured bottleneck.

## 2. Audio-aware semantic reasoning (Variant B)

### Implementation tasks

S4.1: create AudioSemanticAdapter that receives rolling causal audio context plus stable ASR text. Use LFM3-Audio-2B in text-output mode. Keep fast acoustic control at 80 ms. Semantic model receives bounded audio windows at meaningful updates, not every policy tick. Align audio sample indices with text evidence; record context versions and missingness. Test whether the model benefits from both modalities or simply follows a conflicting transcript.

```python
# Model card load pattern [1]; verify pinned revision
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "LiquidAI/LFM3-Audio-2B"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(
    model_id, trust_remote_code=True, device_map="auto", dtype="auto"
).eval()
# Build inputs via processor's documented audio chat template.
# model.generate(..., suppress_mixed=True,
#                suppress_audio_out=True)
```

Use the documented streaming prefill state if the backend supports it; verify whether ingesting new audio during generation is supported. If not, use bounded audio segments and cancel/re-prefill when necessary. Do not share mutable audio cache across sessions. Review remote code, license and audio privacy. [1]

### Audio context policy

Start with 1–3 seconds of recent speech plus transcript history, not the full session waveform. Add a configurable trigger for acoustic ambiguity, e.g. low ASR stability, prosodic change or an instruction about tone. Test fixed rolling window vs selective audio access. Keep audio timestamps and ensure no future data enters student observations. Measure whether direct audio input improves intent and tone interpretation; predictions of emotion are uncertain signals, not ground truth.

### Acceptance gates

Preserve task/tool success; compare speech comprehension under noise, hesitation, prosody, negation and correction. Track extra audio prefill time, memory and cache eviction. If the audio model worsens latency without semantic gain, retain Variant A and pass compact acoustic metadata instead.

## 3. Audio-only and native output variants

### Variant C: use the existing audio model for speech generation

LFM3-Audio-2B uses LiquidCodec with 24 kHz speech output and 12 codec tokens per 80 ms frame per its card [1]. Use the documented generator/decoder and stream decoded chunks to the same bounded playback queue. Separate user audio input, assistant audio output, text/tool events and policy clock. A separate ASR may still be needed for observability, semantic verifiers and fast correction evidence.

Main risk: the public API may not accept new user audio while continuing an existing speech generation. Implement a capability probe: start decoding assistant audio, append a new user chunk without resetting, then check whether subsequent outputs condition on it and whether caches remain valid. If unsupported, use cancellation and restart; call it system-level duplex, not native simultaneous decoding.

### Variant D: true model-level duplex adaptation

Duo [2] uses a shared backbone, packed audio/text streams, learned emission heads and independent reasoning bursts; Moshi [3] is another native duplex reference. An analogous design could attach streaming audio embeddings and emission heads to LFM3 text or audio backbone. It requires actual architecture work, not simply setting inputs_embeds.

Define per-tick audio inputs and assistant output slots, delayed text alignment, modality-specific projections, causal masking, cache-aware time positions and a causal codec head. Keep original text vocabulary; predict WAIT separately. For hybrid convolution/attention layers, preserve correct recurrence per stream or explicitly learn shared recurrence; naive flattening changes timing/state. Include a causal read-only query for silent streams if appropriate. Train on speaker-separated speech with text and audio supervision, and test no-future leakage.

### Model adaptation objective

L = L_emit + L_text + L_audio + lambda_KD L_KD + lambda_WL L_WL. Use teacher token distributions at compatible causal positions, text cross-entropy where teacher alignment is absent, and the appropriate codec/flow objective for the actual speech head. Do not assume a pretrained TTS flow head can be transplanted without alignment. Use frozen base + trainable projection/LoRA first; unfreeze only if necessary. This is higher risk, cost and complexity than the external policy.

## 4. Advanced delayed-stream mechanisms

### Speculative TTS and two-phase commit

Stage 1 drafts text ahead of speech. Extend to speculative PCM generation before audible emission. Add a synthesis head (WAIT/PREPARE) to the policy or condition it on the generation head. Track separate text lead, synthesized lead and transmitted lead. On revise/yield, invalidate pending PCM and flush client. Penalize wasted synthesis and validate quality at phrase boundaries. Never send speculative PCM to audible playback without a commit gate.

### Adaptive scheduling and duration modeling

AdaptDuplex [4] motivates dynamic interaction windows; RUBATO [5] motivates independent real-time and reasoning clocks. Instead of choosing only WAIT/EMIT, optionally predict an emission hazard or duration bin; the next 80 ms decision may override it. Use event-driven policy wakeups for stop requests but preserve fixed-clock observations for training. Allow generation and tools to run faster than speech while capping spoken text lead.

### Bounded conversational memory

Keep recent audio in a ring buffer and longer text in a compact timeline. Relevance-select old context and preserve user floor instructions. When new ASR evidence arrives, revision should be based on longest unchanged prefix and actual played text. Cache rollback for hybrid LFM requires both attention and convolution state; prototype with cancel/re-prefill before checkpoint branching. Verify exact logits against a clean recompute.

### Hierarchical control

Fast acoustic head (20–80 ms) handles reversible pause and emergency yield. Slow semantic head (200–600 ms or events) decides correction, resumption, tool behavior and long-context preferences. This reduces unnecessary LLM calls, but a fast head must not permanently yield on every backchannel. Train the two heads jointly or with masked losses; report separate acoustic reflex and semantic decision latency. Compare to a single GRU at matched parameter and compute budgets.

#### Adaptive ASR drain and shared acoustic representations

Compare fixed normal decoding with a verified live flush mechanism. If Stage 3 establishes reliable causal flush semantics, add a separate masked DRAIN/WAIT head with an explicit compute and tail-error cost. The policy may request a drain only at a valid candidate boundary, and runtime invariants still override it. Use faster-than-real-time processing as an optimization, never as fictional future acoustic context. An exploratory variant can expose frozen Kyutai internal Mimi/STT features if the chosen implementation provides them; this requires a capability probe and possibly a custom backend. Do not assume Rust WebSocket Step messages contain hidden states. Compare incremental utility against VAP and raw semantic VAD before adding a learned projector.

## Additional feature options

Streaming ASR uncertainty, causal speaker-aware embeddings, semantic entailment between draft and revised transcript, learned TTS duration estimates, noise/echo flags and user-specific turn preference (with consent). All are optional config providers, not mandatory dependencies.

## 5. Advanced post-training and constrained RL

### When to adapt the LLM

If frozen LFM3 struggles with partial context, train LoRA using micro-turn transcripts, explicit actions and only causal evidence, inspired by DuplexCascade [6]. Keep the external controller for quick reflexes. Target response drafts, revisions and interrupted-history reconstruction. Use original text LLM as a teacher to preserve semantic capability; align teacher/student token positions using available information, not the final future transcript. Duo uses forward KL distillation on aligned text predictions [2].

On-policy distillation: sample student trajectories, construct teacher-readable causal chat histories, obtain teacher distributions at equivalent semantic positions, and minimize forward KL. For control labels use WL and supervised losses separately. Distillation cannot compensate for all lost acoustic cues, so evaluate tool use and reasoning before and after.

### Adaptive RL objectives

Use verifier-based GRPO for local scenario groups. Add counterfactual branching and hard negative scenarios (false interruptions, side speech, delayed ASR). PPO is a comparison for dense long-horizon reward. Prefer explicit constraints over adding arbitrary large reward weights: task success ≥ baseline minus margin, false interruption below threshold, compute budget and maximum p95 stop latency. Use development-set Lagrange multipliers updated on measured constraint violations; enforce deterministic safety constraints at runtime regardless of policy.

```python
# Conceptual constrained objective; nonnegative multipliers
R_aug = R_naturalness - sum(lam[k] * cost[k] for k in limits)
# Update multipliers from dev/rollout estimates, not test:
lam[k] = max(0, lam[k] + eta * (mean_cost[k] - limits[k]))
```

Use costs with consistent units and normalize by opportunities. Keep semantics reward independent from timing [7]. Include direct WL on rare overlap events to avoid all-identical groups [8]. Add human preference judgments only after calibrating agreement and measuring judge bias; distinguish these from RLVR.

### Research extensions

Compare trajectory GRPO vs leave-one-out baseline, event-local group credit vs full episode advantage, learned critic vs no critic, and adaptive delay vs fixed heuristics. Freeze all non-target modules per ablation. Report uncertainty, reward hacking and failure cases. Do not claim novelty before a broader literature review.

## 6. Advancement gates and reading list

### Stage 4 task matrix

S4.1 audio-aware text reasoning: pass matched semantic/latency tests. S4.2 audio-output capability probe: validate simultaneous ingest/decode or document fallback. S4.3 speculative TTS: measure p95 latency versus wasted compute and interruption. S4.4 hierarchical policy: compare to GRU at same task distribution. S4.5 LoRA and distillation: preserve held-out text reasoning/tool success. S4.6 optional native duplex model: verify causal training/decoding, audio quality and full-duplex benchmark. Stop if benefits do not justify complexity.

### References (verified relevance, 27 Nov 2026)

[1] Liquid AI. LFM3-Audio-2B model card. https://huggingface.co/LiquidAI/LFM3-Audio-2B ; LFM3 family https://huggingface.co/blog/LiquidAI/lfm3 — streaming encoder, codec and text-only output mode.

[2] Thuesen. How we built Duo (2026). https://duplexio.ai/blog/how-we-built-duo/ — integrated streams, packing and teacher distillation; preview described, not a reproduced implementation.

[3] Moshi: a speech-text foundation model for real-time dialogue (2024). https://arxiv.org/abs/2410.00037 — native duplex architecture.

[4] AdaptDuplex: From Static to Adaptive Full-Duplex Spoken Dialogue (2026). https://arxiv.org/abs/2609.29217 — adaptive interaction windows.

[5] RUBATO: Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can (2026). https://arxiv.org/abs/2610.14299 — reasoning versus real-time clock.

[6] DuplexCascade (2026). https://arxiv.org/abs/2603.09180 — text LLM micro-turn adaptation.

[7] DuplexPO (2026). https://arxiv.org/abs/2607.07148 — decoupled conversational objectives.

[8] Window Likelihood (2026). https://arxiv.org/abs/2610.35581 — direct short-window outcome optimization.

[9] Delayed Streams Modeling (2025). https://arxiv.org/abs/2509.08753 ; Factorized DSM (2026). https://arxiv.org/abs/2610.04333 — streaming alignment and emission decisions.

#[ASR] Kyutai model card and semantic VAD/flush: https://huggingface.co/kyutai/stt-1b-en_fr ; https://kyutai.org/stt/ ; https://github.com/kyutai-labs/unmute.

## Final research decision

Start with A, then B, then C or D only if the earlier experiments identify a clear benefit. This preserves the original requirement: learn how to coordinate trained specialists before investing in end-to-end multimodal training. All advanced techniques are proposals; the documents do not establish measured performance or novelty.

