# Stage 3 — RL training, benchmarking & deployment

> ADSD v2 · Revised 27 November 2026 · Implementation backlog and technical guide

[Stage 1](Stage_01_Specialist_Models_and_Runtime.md) | [Stage 2](Stage_02_Duplex_Policy_and_Learning.md) | [Stage 3](Stage_03_RL_Training_Benchmark_Deployment.md) | [Stage 4](Stage_04_Advanced_Strategies.md)

Train the controller end to end, optimize configurations against held-out scenarios, and expose a browser-based full-duplex test harness.

## 1. End-to-end training architecture

Deliverable: an experiment runner with reproducible SFT/WL/GRPO training, optional PPO baseline, checkpoint promotion gates, evaluation and a local HTML test client. End-to-end refers to interaction with the complete runtime; the specialists remain frozen and are not differentiated through.

### Training ladder

A. Feature replay: precompute causal ASR/acoustic streams and simulate draft/PCM latency. Fast enough for many parallel groups. B. Real audio replay: run the Stage 1 models and playback simulator, capturing actual latency and errors. C. Interactive user simulation: branch user audio and intent in response to assistant behavior. D. Consented human sessions: validate naturalness and calibrate verifiers; only use for training with permission. Recorded fixed audio cannot supply counterfactual reactions. Do not equate replay improvement with interactive improvement.

### Agile implementation backlog

Each story is independently testable. Implement in dependency order; check off only after its acceptance criteria pass. All stories are proposed work, not completed implementation.

### S3.1 — Replay and interactive environment
**Depends on:** S2.5  
**User story:** As an ADSD engineer, I want to implement replay and interactive environment so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Create branching scenarios, latency models and live specialist replay; capture Kyutai tail delay/flush behavior.
- [ ] **Acceptance criteria:** Same seed/scenario defines each group; counterfactual user branches work; state-dependent observations regenerated after actions.

### S3.2 — End-to-end training
**Depends on:** S3.1  
**User story:** As an ADSD engineer, I want to implement end-to-end training so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Run SFT → WL → GRPO using verifiers; checkpoint/resume; optionally compare PPO.
- [ ] **Acceptance criteria:** Train/validation separate; logs include reward components, zero-variance groups, clip/KL, compute and reproducibility hashes.

### S3.3 — Optimization and benchmark
**Depends on:** S3.2  
**User story:** As an ADSD engineer, I want to implement optimization and benchmark so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Sweep delay, VAD feature configuration, flush, speculation and buffers with matched scenarios.
- [ ] **Acceptance criteria:** Hold-out test locked; report uncertainty, ASR errors, onset/stop timing and task success; no promotion on average reward alone.

### S3.4 — Live browser harness
**Depends on:** S1.5, S3.2  
**User story:** As an ADSD engineer, I want to implement live browser harness so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** FastAPI and WebSocket, AudioWorklet capture/playback, generation cancellation, timeline and acknowledgement.
- [ ] **Acceptance criteria:** Live microphone remains active during output; no stale generations; distinguish device playout from server send time; test reload/disconnect.

### S3.5 — Deploy and evaluate
**Depends on:** S3.3, S3.4  
**User story:** As an ADSD engineer, I want to implement deploy and evaluate so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Resource limits, model warmup, local deployment, privacy controls and rollback.
- [ ] **Acceptance criteria:** Run live overlap suite, export benchmark report; fall back to heuristic on policy mismatch or failure.

## Research basis

Duo's use of direct event likelihood and grouped ASR optimization motivates combining WL and group-relative optimization, not replacing the local loss with sampled binary rewards [1,2]. DuplexPO supports disentangling conversational and semantic objectives [3]. GRPO and PPO provide the update rules [4,5]. The specific simulator and reward contract here are engineering proposals.

## 2. Scenario environment and RLVR reward

### Scenario manifest and transitions

Scenario = user goal, initial history, user speech events, available draft candidates, tool truth, interruption/backchannel windows, latency profile and branch rules. Use deterministic seed for exogenous timing and independently seeded policy sampling per group member. At each 80 ms step: publish arrived input events, observe causal state, sample ordered masked actions, advance LLM/TTS/queue timers, simulate client playout and user reaction, compute event rewards. End after task completion or a hard time horizon. Return terminal and truncated separately.

### Verifier components (initial weights)

Turn onset +2 if meaningful speech starts in allowed window; -3 if premature. Yield +2 if audible stop in target window; -4 if no stop. Listener feedback +1 if appropriate ACK, -2 for false stop. Semantic +3 if task succeeds (exact answer, structured slot or sandbox tool state). Late response -0.1 per overdue tick, capped per event; wasted draft -0.02 per token; discarded synthesized audio cost per second; churn -0.2 per unnecessary state switch. Normalize by event opportunities to avoid rewarding longer conversations. Award each event at most once; a missed event must incur a penalty at its deadline.

Do not penalize all overlap: listener feedback and cooperative overlap can be useful. Evaluate stop latency from user onset to actual playout stop. Only assess semantic content that reached the user or a committed, authorized tool operation. Text judge/human preferences are separately reported and never called deterministic RLVR.

```python
reward = (
    2 * turn_ok
    + 2 * yield_ok
    + ack_ok
    + 3 * task_ok
    - 3 * premature
    - 4 * missed_yield
    - 2 * false_stop
    - 0.1 * min(overdue_ticks, 20)
    - 0.02 * wasted_tokens
    - 0.2 * switches
    - 0.5 * discarded_audio_seconds
)
```

#### Kyutai-specific environment and verifiers

The default replay profile uses Kyutai 1B Rust/Candle with a 24 kHz input and 80 ms ASR frames. Include the actual distributions of Word and Step availability, model lag, missing VAD, marker completion and flush time; randomize them based on Stage 1 logs. Keep real user onset/end annotations independent of the ASR output. Fast reaction to user onset must not depend exclusively on the delayed transcript.

Add deterministic tests: no missing real capture frames, no duplicate or omitted tail words in drain fixtures, no post-cancel stale generation, monotonically mapped actual audio sample positions, and no access to future ASR events. For open-ended recognition compare WER and task outcomes rather than demand exact text equality for all natural utterances. Flush/revision decisions should not receive rewards for artificially moving audio timestamps. Stage 3 first treats flush as a config toggle; an action head is an optional Stage 4 experiment. Reward useful speech and task completion, not raw VAD confidence.

## Anti-reward-hacking checks

No speech at all fails task and turn completion; random frequent acknowledgements incur false ACK penalty; premature speech cannot get latency credit; repeated yield cannot earn multiple rewards. A model that drops user audio fails a hard invariant independent of reward. Log each verifier outcome and total reward. Branch user simulator when assistant interrupts, stays silent, or answers correctly. Include randomized ASR errors, compute jitter and background speech. Validate simulated distributions against real traces.

## 3. Full training loop and reproducibility

The companion reference script is a runnable CPU simulator covering data loading, SFT, WL, GRPO and PPO. The production loop below defines integration points with Stage 1 adapters. Do not deploy a policy trained only on the toy environment.

```python
for update in range(cfg.updates):
    old = frozen_copy(policy)
    groups = []
    for scenario in sample_train_scenarios(cfg.groups):
        # Same starting conditions; independent sampled actions
        group = [rollout(env.reset(scenario), old) for _ in range(cfg.group_size)]
        groups.append(group)
    # rollouts store obs, sampled masks, actions, old logp,
    # reward components, terminal flags, and reference logp
    batch = pad_groups(groups)
    adv = group_adv(batch.episode_rewards).flatten()
    for epoch in range(cfg.update_epochs):
        logits, values, _ = policy(batch.obs)
        new_logp, kl, entropy = evaluate_actions(logits, batch.actions, batch.legal, reference)
        loss = clipped_loss(new_logp, batch.old_logp, adv, batch.valid)
        loss += cfg.kl_beta * masked_mean(kl, batch.valid)
        loss -= cfg.entropy * masked_mean(entropy, batch.valid)
        loss += cfg.wl_alpha * window_loss_on_anchor_batch()
        loss += cfg.sft_beta * sft_loss_on_anchor_batch()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
    log_metrics(groups, loss)
    if should_eval(update):
        evaluate_and_checkpoint(policy)
```

Pseudocode: functions map to the repo interfaces in Stages 1–2. Collect whole sequences or preserve recurrent burn-in; never shuffle isolated frames. Re-evaluate active conditional masks stored in rollouts. For PPO replace group advantages with GAE, include value loss, and bootstrap truncated horizons. Freeze behavior policy during every collection; no stale asynchronous rollouts initially.

### Checkpoint and logs

Save model/optimizer, RNG (Python/NumPy/Torch/CUDA), config hash, normalizer, asset and split manifests, update counter and reference checkpoint hash. Log average reward and each component, success rates, reward variance, constant groups, KL, entropy, clip fraction, gradient norm, steps/s and GPU/CPU usage. Evaluate fixed seed sets across updates; stop on instability or safety gate violation.

## 4. Config-driven experiments and optimization

```yaml
training:
  algorithm: grpo  # or ppo, sft, wl
  frame_ms: 80
  group_size: 8
  groups_per_update: 16
  updates: 1000
  update_epochs: 4
  learning_rate: 0.0002
  clip_epsilon: 0.2
  kl_beta: 0.02
  entropy: 0.01
  wl_alpha: 0.5
  sft_beta: 0.1
  gamma: 0.995
  gae_lambda: 0.95
  max_episode_ticks: 256
  seed: 42
  eval_every: 25
  simulator: feature_replay  # audio_replay | branching
```

Starting configuration only. Train on 3 or more seeds. Group size 4/8/16 trades simulation cost against reward variation. Begin with short event-centered trajectories, then extend to multi-turn interactions. For recurrent training do not change hidden width without regenerating compatible checkpoints. Use CPU vectorized replay, GPU only when justified by throughput; live-model rollouts can be separately queued.

### Tuning grid

policy_ms: 40/80/160; draft lead: 320/480/800 ms; audio max: 120/240/360 ms; context update debounce: 160/240/400 ms; speculation enabled/disabled; group size 4/8/16; WL weight 0.1/0.5/1; KL beta 0.005/0.02/0.05. Use sequential search: first scheduler latency, then learning parameters, then cross-factor sweep on top candidates. Optuna or a simple random grid is adequate. Compare on identical scenarios and seeds. Never optimize on test or compare against different hardware without labeling it.

#### Additional tuning grid (Kyutai)

| Parameter | Candidate settings (development only) |
|---|---|
| semantic VAD horizon | 0.5 / 1 / 2 / 3 s heads, after validating mapping |
| semantic VAD threshold (heuristic baseline) | 0.35 / 0.5 / 0.65 |
| flush | off / verified live drain |
| ASR server placement | shared GPU / separate GPU or host |
| ASR server batch size | 1 / 2 / 4, if supported and memory permits |
| fast acoustic path | VAD only / VAD + VAP / VAD + VAP + semantic VAD |

Keep the ASR checkpoint fixed during policy ablations. Changing native model delay is not a free runtime knob; use a separately validated checkpoint/config for that experiment. Record actual p50/p95 transcript availability and tail completion, real-time factor and GPU contention. Compare paired flush on/off with resumed speech and tail-word tests.

## Optimization objective

Select Pareto-feasible configs: maximize task success and naturalness, minimize p95 latency and wasted compute, with limits on false interruption and stale audio. Report mean and bootstrap confidence intervals grouped by conversation/scenario; preserve per-event denominator. Prefer robust settings over a tiny average score gain. Hold out a final test set and run once after config selection. If feasible, evaluate noisy environments and slower CPUs separately.

## 5. Benchmark protocol and promotion gates

Use Full-Duplex-Bench v1/v1.5 as a held-out test for pauses, backchannels, smooth turns and user interruption/overlap [6]. Follow its released scorer and dataset access requirements; newer versions are optional separate tracks. In addition, replay assistant-specific task scenarios with verifier labels. Capture audio output at the client or a faithful playback simulator; do not score merely generated tokens.

### Metrics and denominators

- Response onset: first meaningful audible response minus user reference turn end; report signed median, p90/p95 and premature count. Separate backchannels.
- Yield latency: last audible frame minus interruption onset for genuine takeover; misses reported separately, never silently excluded.
- False-stop rate: unwanted pauses/yields / labelled listener acknowledgements; pause-handling takeover rate uses pause opportunities.
- Backchannel precision/recall and timing distribution; side speech false interruption; user instruction compliance.
- Semantic task success and completeness on actually played text, ASR WER during overlap vs listening only, and tool correctness.
- Compute: peak CPU RSS/GPU VRAM, real-time factors, p95 tick time, useful draft fraction, discarded PCM duration, underruns and network load.
### Ablations

B0 half duplex; B1 streaming VAD interruption; B2 heuristic delayed stream; E1 SFT; E2 SFT+WL; E3 GRPO/RLVR; E4 PPO with matched interaction budget; E5 adaptive speculation and speculative TTS; E6 audio-aware LLM. Hold ASR/TTS and tasks constant for controller ablations. Compare pretrained native duplex systems separately to avoid conflating model quality with orchestration.

### Proposed acceptance thresholds (not measured)

Zero stale PCM after cancellation acknowledgment and zero dropped mic frames under tested load; p95 policy compute < 80 ms; median response onset 200–500 ms where feasible; p95 yield target < 300 ms; interruption recall ≥90%; false stops <5%; semantic success no more than 2 percentage points below baseline, with uncertainty reported. If any critical gate fails, keep heuristic fallback and investigate. Use human listening A/B on balanced, consented recordings; blinded raters score naturalness, interruption and answer completeness.

## 6. Simple browser UI and deployment protocol

### Local test harness design

FastAPI serves static index.html and /ws. Browser uses getUserMedia with echoCancellation, noiseSuppression and autoGainControl options; AudioWorklet captures PCM and plays a bounded ring buffer. Use secure context (localhost or HTTPS). Capture actual AudioContext.sampleRate, resample with a stateful resampler; never assume the browser honors a requested 16 kHz rate. [7]

WebSocket messages: hello {session, wire_hz, frame_ms}; mic frames {seq, capture_sample, pcm}; server audio {gen_id, seq, start_sample, pcm}; control {type: pause|resume|flush, gen_id}; client ack {gen_id, played_sample, flushed}; trace {partial, draft, played, action, queue_ms}. For binary frames define fixed header version, byte order and PCM16 little-endian payload. JSON/base64 is acceptable for a single-user debug UI but not efficient. Separate priority control queue from audio to bound cancellation delay.

```html
<!-- index.html: conceptual integration points -->
<button id="start">Connect microphone</button>
<button id="stop">Stop session</button>
<pre id="trace"></pre>
<script type="module">
// on start: connect websocket, request mic, create AudioContext
// load capture/playback AudioWorklet modules; connect capture
// to a muted sink, playback to audio destination; send frames
// on server flush: clear client ring and acknowledge generation
// on trace: use textContent (not innerHTML)
// on stop: stop tracks, close context + socket, release buffers
</script>
```

The companion HTML is an offline scenario visualizer, not the live microphone client. Implement worklets and the WebSocket server as listed in this stage, then test end-to-end with the actual models.

### Live test checklist

Speak during playback; say “hmm” and continue listening; interrupt with “wait”; pause halfway through a sentence; change intent; add background speech; disconnect mid-response; simulate jitter and slow TTS. Verify played acknowledgements, queue clearing, generation isolation and no echo-triggered replies. Browser ACK estimates rendered samples, not human perception; measure physical audio loopback where possible.

## 7. Operational rollout and references

### Deployment tasks

Run backend on loopback, one session initially. Model workers load once and warm up. Pin CPU thread pools; collect latency and memory. Add per-session limits, backpressure, graceful cancellation, authentication and TLS before remote use. WebRTC/LiveKit may replace WebSocket without altering policy interface. Do not store raw audio by default; provide consent and retention settings. Check policy feature schema and model manifest at startup. If checkpoint incompatible, use heuristic. Version server protocol and health endpoint. Use allowlisted/sandboxed tools; speculative drafts never trigger real-world side effects.

### Suggested CLI workflow (proposed entrypoints)

```bash
python -m duplex.data.preprocess --config configs/train.yaml
python -m duplex.rl.train --config configs/sft.yaml
python -m duplex.rl.train --config configs/wl.yaml
python -m duplex.rl.train --config configs/grpo.yaml
python -m duplex.eval.sweep --config configs/sweep.yaml
python -m duplex.eval.bench --config configs/test.yaml
python -m duplex.server.app --config configs/deploy.yaml
```

The production commands above are implementation tasks, not existing scripts. Companion example: python train_reference.py --algorithm grpo --updates 5 (see its README).

### Research sources

[ASR] Kyutai model and project documentation: https://huggingface.co/kyutai/stt-1b-en_fr ; https://kyutai.org/stt/ ; https://github.com/kyutai-labs/unmute. Use these to ground the timing/flush baseline, not to claim measured local performance.

[1] How we built Duo. https://duplexio.ai/blog/how-we-built-duo/ (2026).

[2] Window Likelihood for Interruptions and Backchannels. https://arxiv.org/abs/2610.35581 (2026).

[3] DuplexPO. https://arxiv.org/abs/2607.07148 (2026).

[4] DeepSeekMath (GRPO). https://arxiv.org/abs/2402.03300 (2024).

[5] Proximal Policy Optimization. https://arxiv.org/abs/1707.06347 (2017).

[6] Full-Duplex-Bench. https://arxiv.org/abs/2503.04721 ; https://github.com/vtrinh-nvidia/Full-Duplex-Bench — benchmark protocol and scorer.

[7] MDN AudioWorklet. https://developer.mozilla.org/en-US/docs/Web/API/AudioWorklet — low-latency browser processing.

Exit deliverables: trained candidate checkpoint, reproducible evaluation report with uncertainty, benchmark logs, actual runtime UI, deployment manifest, rollback path and documented failed gates. No real models were run or benchmarks measured for this blueprint.

