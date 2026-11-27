# Stage 2 — Duplex policy & learning objectives

> ADSD v2 · Revised 27 November 2026 · Implementation backlog and technical guide

[Stage 1](Stage_01_Specialist_Models_and_Runtime.md) | [Stage 2](Stage_02_Duplex_Policy_and_Learning.md) | [Stage 3](Stage_03_RL_Training_Benchmark_Deployment.md) | [Stage 4](Stage_04_Advanced_Strategies.md)

Design the temporal policy, prepare full-duplex datasets, implement supervised learning, Window Likelihood, and group-relative RL with verifiable rewards.

## 1. Policy architecture and training plan

Deliverable: a small, model-independent causal controller and a reproducible dataset/learning package. Freeze the Stage 1 specialists. The controller controls scheduling and audible behavior, not the content vocabulary. It can operate on a CPU at 12.5 Hz while the LLM runs independently.

### Why factorize?

Duo and Factorized DSM separate emission timing from token prediction [1,2]. For an external controller we factorize scheduling into ordered, conditional heads: floor (HOLD, PAUSE, YIELD, RESUME), generation (IDLE, DRAFT, REVISE), emission (WAIT, EMIT), and backchannel (NONE, ACK). One categorical head cannot easily represent drafting while waiting. A shared causal GRU is the first backbone; a short-window Transformer is an ablation. Use learned semantic features and runtime telemetry, not just VAD.

### Agile implementation backlog

Each story is independently testable. Implement in dependency order; check off only after its acceptance criteria pass. All stories are proposed work, not completed implementation.

### S2.1 — Policy interface and action masks
**Depends on:** S1.5  
**User story:** As an ADSD engineer, I want to implement policy interface and action masks so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Define feature schema v2, four heads, conditional masking and deterministic dispatcher.
- [ ] **Acceptance criteria:** All states have legal no-op; mask and log-prob parity between rollout/training; old checkpoints rejected.

### S2.2 — Causal duplex dataset loader
**Depends on:** S2.1  
**User story:** As an ADSD engineer, I want to implement causal duplex dataset loader so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Ingest licensed dual-channel data, run Kyutai at real-time pace, store Step probabilities, availability times and labels.
- [ ] **Acceptance criteria:** Speaker/scenario split checks; pad/burn-in masking; streaming vs replay observations match; no future ASR words or VAD leakage.

### S2.3 — Supervised controller
**Depends on:** S2.2  
**User story:** As an ADSD engineer, I want to implement supervised controller so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Train floor, generate, emit, ACK heads with masked supervised losses.
- [ ] **Acceptance criteria:** Per-event confusion and calibration reported; save checkpoint, normalization, feature hash and seeds.

### S2.4 — Window Likelihood
**Depends on:** S2.3  
**User story:** As an ADSD engineer, I want to implement window likelihood so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Implement event windows for yield and continuation, optional latency shaping and auxiliary SFT.
- [ ] **Acceptance criteria:** Numerical tests compare hand-computed hazards; invalid windows rejected; held-out event metrics reported.

### S2.5 — GRPO/RLVR and PPO baseline
**Depends on:** S2.4  
**User story:** As an ADSD engineer, I want to implement grpo/rlvr and ppo baseline so the stage can be integrated and evaluated reproducibly.

- [ ] **Implementation:** Implement recurrent trajectory grouping, old log probs, reference KL and deterministic rewards; optional PPO/GAE.
- [ ] **Acceptance criteria:** Unit tests for equal rewards, terminal masks, joint probabilities and repeated updates; synthetic smoke training runs; no claim of real-user gain.

## Algorithm decision

Use SFT → SFT+WL → GRPO with verifiable rewards. RLVR defines how reward is obtained, GRPO defines how the policy is optimized; they are complementary, not competing algorithms. The critic-free GRPO is cheap and convenient when many short variations of a common scenario can be simulated. PPO may be better for long, dense-reward trajectories. WL provides direct gradients where the desired event is known, even if every sampled rollout fails. [3–6]

### Artifact boundary

This guide specifies the actual project modules and loss functions. The companion training script is an executable synthetic example, not a trained duplex checkpoint or a substitute for collecting the real data.

## 2. Observation and action contracts

### Causal feature vector, version 2

Use x[t] = concat(acoustic, semantic, runtime, instruction, availability). Example 512 floats: 128 user acoustic, 128 assistant acoustic, 96 user semantic, 96 assistant draft/played semantic, 48 runtime, 16 instruction and missingness features. Exact allocation is a design choice. Freeze projections initially or fit normalization only on train split. Include age for every asynchronous signal; never normalize from the test set. VAP can provide probabilities rather than full embeddings; use a separate projection or padding with presence flags. [7]

Runtime fields: user speech and silence duration, playback activity, draft length, audio backlog, current revision, last action, draft age, ASR stability, tool pending, time since acknowledgement and estimated speech lead. Semantic fields include user instruction e.g. do not interrupt, partial user text, draft relevance and last played phrase. Store actual versioned feature names and normalization statistics.

#### Kyutai-specific observation contract

Keep the 512-dimensional proposal as a configurable capacity, not a fixed schema. Reserve slots in the acoustic/runtime and availability groups for the four semantic VAD horizons, feature-valid bits, feature age, observed ASR lag, pending transcript tail, candidate end-of-turn and flush state. Define named fields and schema hash before training; all providers map into this schema. Missing scores use a neutral numeric fill **and** a false validity flag. Fast VAD and dual-channel VAP remain independent of the semantic VAD prediction.

Human recordings provide ground-truth speech spans and future pause labels for supervision, never for the policy observation. The server's semantic VAD is a model feature, not a ground-truth event label. Accelerated offline preprocessing must preserve measured/realistic arrival schedules; never use fast offline completion as though it were live evidence. If flush changes the available text or timing in RL, simulate/replay that branch causally rather than reusing one fixed feature timeline for every action.

## Conditional action masks

Floor head sampled first: HOLD valid always; PAUSE only while playing; YIELD when speech or queued response exists; RESUME only if paused and current generation still valid. Generation head: DRAFT only if no active generation and meaningful context; REVISE only if a newer context exists and draft/response needs replacement. Emission: WAIT always, EMIT only if valid segment available, floor not paused/yielding and buffer below limit. ACK only while user holds floor, assistant not speaking, no pending conflicting audio, and cooldown elapsed.

Mask logits before sampling. Recompute the same conditional masks when training, based on the actual sampled previous heads. Force a valid no-op fallback on every head; never pass an all-masked row to softmax. Ignore forced heads in policy loss (their log probability is zero). Store masks and joint old log probabilities at rollout time.

### Event vocabulary

User speech onset/end, pause-within-turn, user acknowledgement, user takeover/correction, side speech, assistant acknowledgement, response onset, pause/resume, yield, context revision and end of response. Include event confidence and annotation provenance. Speaker identity must come from separate channels or an authorized diarization mechanism, not an assumed VAD label.

### Dataset boundary

Human labels apply to observed floor control and acknowledgement; LLM speculation, pending audio, revision and compute costs exist only in instrumented runtime or simulator traces. Do not invent these labels from human recordings.

## 3. Dataset pipeline and loader

### Sources and split

Fisher parts 1/2 and Switchboard offer natural telephone overlap; obtain appropriate LDC access. CANDOR offers natural conversations and timing metadata; access and redistribution rules must be followed [8–10]. Synthetic scenarios supply assistant-specific corrections, tasks, tools, speech directives, and known semantic goals. Use consented live traces later. Full-Duplex-Bench is evaluation-only; exclude overlapping conversations and speakers from training where identifiers are available. Split by conversation, then speaker or connected speaker group; hold out scenario families and voices. Never randomly split neighboring frames.

### Preprocess

1. Decode separate tracks, align sample indices, preserve silence and overlap, resample to 24 kHz for Kyutai and 16 kHz separately for the acoustic branch; record offset and drift. Reject corrupted tracks.

2. Replay Kyutai in real-time-paced 80 ms / 1,920-sample frames (aggregated from 20 ms capture). Save Step, Word, EndWord and Marker arrival timestamps, not just word alignment. Log the checkpoint revision, stream epoch, backend, processing rate and flush mode. Run causal acoustic encoder using only past user/played audio. Align on 80 ms ticks; store feature availability and valid mask.

3. Annotate human floor events using transcripts, durations and human review. Keep ambiguous examples with low weight or exclude; use future evidence ONLY for targets/verifiers.

4. Simulate internal runtime actions with Stage 1 heuristic, record generated/played segments and latency distributions. Build candidate event windows, e.g. 0–400 ms after interruption; use annotator uncertainty for window bounds.

5. Store episodes in NPZ/Parquet with separate event JSONL, manifest and feature schema hash. Keep audio paths private and license-scoped.

```python
# Proposed manifest record (illustrative)
{
    "episode_id": "e042",
    "split": "train",
    "feature_file": "features/e042.npz",
    "frame_ms": 80,
    "speaker_group": "g17",
    "source": "licensed_corpus",
    "events": [{"type": "interrupt", "start_tick": 35, "end_tick": 40, "confidence": 0.95}],
}
# NPZ: x[T,512], target[T,4], head_valid[T,4],
# legal_0[T,4], legal_1[T,3], legal_2[T,2], legal_3[T,2]
```

### Loader contract

Dataset reads one contiguous episode/window, returns x, action labels, valid masks, event windows, sequence length and burn-in length. Collate pads to longest T, masks padded frames in every loss, never evaluates masked-out labels. Recurrent windows begin at episode start or use burn-in prefix (no loss on burn-in). Use weighted event sampling with ordinary background frames. Track class frequencies and calibration by scenario. The companion code includes a compact Dataset and collate example for synthetic episodes.

## 4. Model and supervised implementation

### Minimal PyTorch model

```python
import torch
from torch import nn


class DuplexPolicy(nn.Module):
    def __init__(self, d=512, h=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())
        self.rnn = nn.GRU(h, h, 2, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(h, n) for n in (4, 3, 2, 2))
        self.value = nn.Linear(h, 1)  # PPO only

    def forward(self, x, h=None):
        z, h = self.rnn(self.inp(x), h)
        return [head(z) for head in self.heads], self.value(z).squeeze(-1), h
```

This has roughly 0.93M parameters at the default dimensions, excluding feature extractors. Head order: floor, generation, emission, acknowledgement. Independent logits are conditioned by action masks based on previously sampled decisions. A future variant can condition downstream logits on embeddings of previous head actions.

### SFT objective

Loss = sum over heads of weighted cross entropy, evaluated only at valid labelled timesteps and valid legal actions. For WL-only examples, do not force exact yield frame labels. Use class weights capped (e.g. 0.5–5) and tune against precision/recall rather than raw frame accuracy.

```python
import torch.nn.functional as F


def sft_loss(logits, labels, valid, legal):
    parts = []
    for k, z in enumerate(logits):
        take = valid[..., k] & (labels[..., k] >= 0)
        if take.any():
            zz = z[take].masked_fill(~legal[k][take], -1e9)
            parts.append(F.cross_entropy(zz, labels[..., k][take]))
    return sum(parts) if parts else logits[0].sum() * 0
```

Training: AdamW, lr 3e-4, grad norm 1, batch 16–32 episodes or 128–256 frames, early stop on validation macro F1 and event errors. Example settings, not validated. Save config, optimizer, seed, feature schema and split hash. Test policy in simulation after each checkpoint.

### Validation

Assert all labelled valid actions are legal. Invariance test: change future inputs; logits through current tick cannot change. Compare batched versus streaming GRU output in eval mode. Log missing features, mask conflicts, class confusion and false interruption rates.

## 5. Window Likelihood (WL)

Window Likelihood directly optimizes a desired outcome over a timing window rather than sampling whether the outcome occurs [3]. For a true interruption, define p[t] as conditional yield hazard while the assistant has not yielded. In a window W, P(yield at least once) = 1 - product(1-p[t]). For a user acknowledgement, optimize survival: P(no yield) = product(1-p[t]). The hazard must be evaluated on a causal, still-speaking path; if action-dependent states change after yield, do not pretend those states were observed in a hold path.

```python
import torch
import torch.nn.functional as F


def window_loss(floor_logits, valid, want_yield):
    # floor: HOLD, PAUSE, YIELD, RESUME; yield index=2
    # legal logits must already be masked; valid=[B,T]
    lp = F.log_softmax(floor_logits, dim=-1)
    hold = torch.logsumexp(lp[..., [0, 1, 3]], dim=-1)
    log_survive = torch.where(valid, hold, 0.0).sum(-1)
    hit = -torch.expm1(log_survive)
    a = -torch.log(hit.clamp_min(1e-8))
    b = -log_survive
    return torch.where(want_yield, a, b).mean()
```

Use nonempty windows and ensure yield is legal somewhere for positive labels. If the desired event is audible cessation rather than permanent yield, define the event as PAUSE or YIELD, aggregate both probabilities and label accordingly. For acknowledgements penalize unwanted pauses separately; otherwise the policy may pause indefinitely without yielding. Floor timing is not a raw ASR token target.

### Latency-aware refinement

The binary likelihood accepts any hit in a window. Add a first-hit timing term using P(first yield at t) = p[t] × product over earlier ticks(1-p). Weight hits near the desired window, and penalize false positives before it. Use a separate onset objective for assistant speech and backchannel emission. Distinguish no-op frames from actual acoustic stop latency, which includes client queue and network.

### Training recipe

Initialize from SFT. Mix event windows and ordinary frames. L_total = L_SFT + alpha L_WL; alpha initially 0.5–1.0. Calibrate on held-out human windows and assess interruption recall vs backchannel false-stop. Ablate exact frame labels against WL. Keep WL auxiliary during RL, to prevent sparse reward failures eroding floor control.

## 6. GRPO / RLVR and PPO implementation

### Preferred: trajectory-group GRPO

Sample G=8 independent policy trajectories from the same scenario initial state, keeping the behavior policy fixed for the group. Match exogenous user script and latency seed (or balanced seeds) while allowing user responses to branch on actions. Compute reward from actual events and task outcomes. Do not group unrelated scenarios. Per-group normalized advantage A_i = (R_i - mean(R))/(std(R)+eps). Constant groups yield zero advantage; log their rate and use WL or harder scenarios, not fictitious reward noise. An optional leave-one-out baseline uses R_i - mean(other R), without group std. [4,5]

For each timestep, joint logp = sum logp of sampled legal heads (conditional masks included). Compute ratio = exp(new_logp - old_logp). Use clipped surrogate with trajectory-level A_i broadcast to valid decision steps; average within trajectory then over trajectories to avoid long paths dominating. Reference regularization: compute exact categorical KL over legal choices at sampled contexts, summed across active heads; reference is frozen SFT+WL. This is a GRPO-style adaptation to multi-action POMDPs, not a claim of equivalence to a specific LLM trainer.

```python
def group_adv(rewards):  # [scenarios, G]
    centered = rewards - rewards.mean(-1, keepdim=True)
    return centered / (rewards.std(-1, unbiased=False, keepdim=True) + 1e-6)


def clipped_loss(new, old, adv, valid, eps=0.2):
    ratio = (new - old).clamp(-20, 20).exp()
    gain = torch.minimum(ratio * adv[:, None], ratio.clamp(1 - eps, 1 + eps) * adv[:, None])
    per_ep = (gain * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return -per_ep.mean()
```

RLVR: interruption handling, event windows, latency, stale audio, wasted tokens and sandboxed tool results are verifiable. Free-form empathy and naturalness need human ratings or a calibrated judge; call these mixed rewards, not strict RLVR.

### Optional PPO

For dense rewards use critic, GAE with terminal masking and clipped actor objective; compute bootstrap on truncations but zero at true terminal. Store recurrent state or replay full trajectories. Normalize advantages across valid steps. Compare equal environment interactions and wall-clock compute, not just number of updates. [6]

### Exit criteria

Unit-test group normalization, old/new probability ratios, zero-variance groups, action masking, KL and padded loss. SFT/WL checkpoints must load into Stage 1 engine and replay without invariant violations.

## 7. References and handoff

[1] Thuesen. How we built Duo (2026). https://duplexio.ai/blog/how-we-built-duo/ — emission decisions and local WL; described system is not the external controller proposed here.

[2] Factorized Delayed Streams Modeling for LLM-based Streaming ASR (2026). https://arxiv.org/abs/2610.04333 — factorized timing/token prediction, adapted here to runtime actions.

[3] Integrate the Reward, Don't Sample It: Window Likelihood for Interruptions and Backchannels in Full-Duplex Speech Models (2026). https://arxiv.org/abs/2610.35581 — direct event-window likelihood.

[4] Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning (DuplexPO, 2026). https://arxiv.org/abs/2607.07148 — conversational reward factorization.

[5] Shao et al. DeepSeekMath (2024). https://arxiv.org/abs/2402.03300 — GRPO baseline. Our trajectory/action-head adaptation is proposed, not their original task.

[6] Schulman et al. Proximal Policy Optimization Algorithms (2017). https://arxiv.org/abs/1707.06347 — clipped policy updates and actor-critic baseline.

[7] Voice Activity Projection. https://erikekstedt.github.io/VAP-pages/ — causal activity prediction from dyadic conversation.

[8] Fisher English Training Speech. https://catalog.ldc.upenn.edu/LDC2004S13 ; https://catalog.ldc.upenn.edu/LDC2005S13 — licensed two-channel speech.

[9] CANDOR corpus paper (2023). https://pmc.ncbi.nlm.nih.gov/articles/PMC10065445/ ; dataset: https://huggingface.co/datasets/betterup/candor-raw — access, annotations and license.

[10] Full-Duplex-Bench (2025). https://arxiv.org/abs/2503.04721 — held-out conversational behavior tests.

#### ASR-specific implementation references

- Kyutai model card and semantic VAD/flush documentation: https://huggingface.co/kyutai/stt-1b-en_fr ; https://kyutai.org/stt/.
- Official mic protocol and pause horizons: https://github.com/kyutai-labs/delayed-streams-modeling/blob/main/scripts/stt_from_mic_rust_server.py.

## Handoff to Stage 3

Deliver policy weights, feature normalizer, dataset manifests and deterministic splits, SFT/WL loss tests, GRPO and PPO unit tests, verifier interfaces, and baseline evaluation. Store the initial policy as the immutable reference. All source URLs were checked for relevance on 27 November 2026; no training corpus or model weights were downloaded for this document.

