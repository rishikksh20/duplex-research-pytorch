# Training guide: architecture, datasets and stage-wise objectives

This guide describes the implemented training code as of **29 November 2026**.
For detailed preparation and runtime commands, see [Stage 2 usage](stage2-usage.md).
The [Stage 2 design guide](Stage_02_Duplex_Policy_and_Learning.md) remains the
research backlog; its examples do not imply completed real-dialogue validation.

## 1. What is trained?

The trainable model is a small **duplex scheduling policy**. It decides when to
draft, revise, speak, stop, resume or acknowledge. The ASR, LLM, TTS and optional
text-feature encoder remain frozen. The policy does not predict the assistant's
word vocabulary, and gradients do not pass through the speech specialists.

For example, after the user changes “India” to “England,” the controller can
cancel the old response and request a revision. The frozen LLM supplies the new
answer, and frozen TTS speaks the committed text.

| Project stage | Training role | Current implementation boundary |
|---|---|---|
| Stage 1 | Establish frozen specialists, streaming runtime and rule baseline | No training objective; also supplies instrumented traces |
| Stage 2 | Prepare causal episodes, train SFT, refine with WL, then GRPO/RLVR or optional PPO | Implemented controller/data/loss code; synthetic feasibility runs and opt-in runtime integration |
| Stage 3 | Train/evaluate against the complete interacting system, with richer user responses and promotion gates | Later work; the Stage 2 simulator does not implement counterfactual human reactions or live RL |
| Stage 4 | Advanced strategies and ablations | Backlog in the [Stage 4 guide](Stage_04_Advanced_Strategies.md) |

The default demo still uses rules. Experimental synthetic checkpoints have not
established an improvement over that baseline.

## 2. Architecture and action space

**Architecture source:** [core/policy/model.py](../core/policy/model.py),
`DuplexPolicy.__init__()` and `DuplexPolicy.forward()`.

```text
Past/current observations x [B, T, D] + presence mask [B, T, D]
          │ train-only normalization; absent values stay zero
          ▼
Concatenate normalized values and presence bits [B, T, 2D]
          ▼
Linear(2D, 256) → LayerNorm → GELU
          ▼
Causal GRU: 2 layers, hidden size 256
          ├── floor head:       4 logits
          ├── generation head:  3 logits
          ├── emission head:    2 logits
          ├── acknowledgement: 2 logits
          └── value head:      1 scalar, enabled for PPO only
```

`B` is batch size; `T` is sequence length; `D` comes from the feature schema.
The default telemetry schema has **55 values**, with 55 separate presence bits.
With semantic width `d` for each of user text, draft and played text, the schema
has `D = 55 + 3d` values. Four logits heads share the GRU representation.

The controller operates on **80 ms ticks / 12.5 Hz**. Acoustic values, partial
ASR text-derived features, signal ages, ASR progress, draft/playback state and
instruction features must be available by the decision tick. Optional semantic
embeddings come from a frozen native Hugging Face encoder. Its identity and
pooling configuration are included in the schema hash.

| Head order | Choices | Example purpose |
|---|---|---|
| 0: floor | `HOLD`, `PAUSE`, `YIELD`, `RESUME` | Distinguish a correction from a listener acknowledgement |
| 1: generation | `IDLE`, `DRAFT`, `REVISE` | Think while listening or replace an outdated draft |
| 2: emission | `WAIT`, `EMIT` | Commit valid draft text to TTS |
| 3: acknowledgement | `NONE`, `ACK` | Emit a short acknowledgement when legal |

For example, `(HOLD, DRAFT, WAIT, NONE)` represents drafting without speaking.
`(YIELD, REVISE, WAIT, NONE)` represents replacing an active response after new
input, when the current state makes that combination legal.

Logits are independent heads; **conditional masks** enforce the effects of the
preceding selected heads. Masks are recomputed from the actual sampled prefix
for RL, and the recorded label prefix for supervised learning. A yield/revision
cannot emit an invalidated old draft. A head with only one legal choice is
forced and has log probability zero.

Sources: [actions.py](../core/policy/actions.py) (`VOCABULARY`, `Decision`),
[masks.py](../core/policy/masks.py) (`action_context`, `head_mask`),
[probability.py](../core/policy/probability.py) (`distribution`), and
[observations.py](../core/policy/observations.py) (`ObservationSchema`, `observe`).

## 3. Datasets: actual inputs and named candidate corpora

There is no automatically downloaded human training corpus in this repository.
External corpus names below identify candidate inputs from the design guide;
they are not already installed, annotated or used by the default trainer.

| Dataset/source name | Role in this project | Preparation/status |
|---|---|---|
| `synthetic_abstract_runtime` | Current algorithm-check dataset for SFT, WL and synthetic RL | Generated locally by `synthetic_dataset()`; scripted question, correction, acknowledgement and hesitation scenarios with short/long/delayed variants |
| Instrumented local runtime traces | Supervision for actual draft/revision/emission decisions and observed model/playback timings | Collect with `policy.record=true`, then export with source/identity metadata |
| [Fisher English Training Speech Part 1, LDC2004S13](https://catalog.ldc.upenn.edu/LDC2004S13) | Candidate conversational telephone speech for floor/ACK annotations | External LDC corpus; corresponding transcripts are a separate release, LDC2004T19 |
| [Fisher English Training Part 2, Speech, LDC2005S13](https://catalog.ldc.upenn.edu/LDC2005S13) | Additional candidate two-channel conversation audio | External LDC corpus; corresponding transcript release is LDC2005T19 |
| [Switchboard-1 Release 2, LDC97S62](https://catalog.ldc.upenn.edu/LDC97S62) | Candidate two-sided telephone conversations for overlap and turn-taking examples | External corpus; convert selected recordings into the aligned stereo source format |
| [CANDOR, `betterup/candor-raw`](https://huggingface.co/datasets/betterup/candor-raw) | Candidate dyadic conversation source from the roadmap | Access-controlled external dataset with its own terms; it requires media preparation and annotation before this importer can use it |
| Consented local dialogue recordings | Deployment-specific floor/ACK examples and eventual validation | User-supplied, aligned separate tracks with stable speaker IDs and actual access/consent metadata |
| [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) | Held-out evaluation of conversational behavior | Evaluation-only in this repository; the dataset validator rejects it in train/validation splits |

Fisher, Switchboard and CANDOR are data-source options, not built-in download
adapters. Obtain appropriate access and prepare local source records. The current
importer consumes aligned two-channel audio; it does not directly unpack every
corpus's archive, video, transcript or annotation format.

### What each type of data can supervise

- **Human conversations:** observed floor behavior and acknowledgements, with
  annotation provenance. They do not reveal an AI's internal draft, compute
  requests or pending PCM queue. Those labels/features remain unavailable.
- **Runtime/simulator traces:** generation, revision, emission and resource state
  are directly instrumented. Rule-produced targets are imitation targets, not
  independently established optimal decisions.
- **WL hold paths:** annotated event windows evaluated while the assistant is
  still speaking. Post-yield observations cannot be reused as a hold path.
- **Current GRPO/PPO:** synthetic scenarios explicitly present in the training
  manifest. The RL collector does not train directly from an arbitrary fixed
  human feature timeline, and rejects semantic-feature checkpoints.

With `--synthetic 24`, preparation creates **24 scenarios and 48 episode files**:
one rule demonstration and one hold-path episode per scenario. Each default
scenario lasts 64 ticks, or 5.12 simulated seconds. These are abstract state
sequences; no speech is synthesized by this environment. The original four
`data/scenarios/*.json` tone fixtures remain separate runtime tests.

### Data contract

Each manifest identifies the source, license, conversation, speakers, family,
split, feature files, annotation files and checksums. NPZ episodes include:

```text
x[T,D], present[T,D], available_ns[T,D], observed_ns[T], capture_sample[T]
context[T,C], target[T,4], head_valid[T,4], schema_hash
```

Event windows are stored separately, with `start_tick`, exclusive `end_tick`,
confidence, provenance, and optional `objective` / `want_event` fields.

Connected conversations/speakers, voices and scenario families cannot cross
splits. Normalization is fit on present **training** features only. Unknown
labels use `-1` and false validity. Padding and burn-in are excluded from losses.
Future annotations can provide targets but cannot become observation features.

Sources: [prepare_policy_data.py](../script/prepare_policy_data.py),
[dataset.py](../script/policy/dataset.py) (`assign_splits`, `PolicyDataset`, `collate`),
and [preprocess.py](../script/policy/preprocess.py) (`collect_dialogue`).

## 4. Training sequence at a glance

```mermaid
flowchart LR
    D[Causal episodes and train-only normalization] --> S[SFT]
    S --> W[SFT plus Window Likelihood]
    W --> G[GRPO plus reference KL and WL anchors]
    W --> P[Optional PPO plus value loss, reference KL and WL anchors]
    G --> E[Held-out evaluation and shadow mode]
    P --> E
```

| Step | CLI objective | Initialization | Training signal | Output example |
|---|---|---|---|---|
| A: data preparation | No optimizer | Frozen providers or synthetic environment | Causal observations, action targets, event windows | `runs/stage2/data/manifest.json` |
| B: supervised controller | `sft` | Fresh GRU, or explicitly supplied compatible checkpoint | Legal, known per-head action labels | `runs/stage2/sft/best` |
| C: timing refinement | `sft-wl` | SFT checkpoint | Supervised labels plus event-window likelihood | `runs/stage2/wl/best` |
| D: preferred RL path | `grpo` | SFT+WL checkpoint, also frozen as the reference | Verifiable synthetic trajectory reward plus KL and WL | `runs/stage2/grpo/best` |
| D alternative: critic baseline | `ppo` | SFT+WL actor; add a value head if absent | GAE actor advantage, clipped value regression, KL and WL | `runs/stage2/ppo/best` |

GRPO and PPO are alternatives from the same WL checkpoint. The implemented PPO
path does not require first running GRPO. Continuations require the original
dataset split hash. Objectives after SFT require valid hold-path windows; RL
also requires explicit synthetic training scenarios and the telemetry schema.

## 5. Step B — Supervised fine-tuning (SFT)

**What it looks like:** provide a contiguous observation sequence and the desired
four-head actions at labelled ticks. For instance, a correction can supervise
`YIELD` and `REVISE`, while a valid completed draft can supervise `EMIT`.
Only heads with known, legal targets contribute to the loss.

For head `h`, let `M[t,h]` combine sequence validity, head-label validity and the
requirement that the head has more than one legal choice. Let `w[h,c]` be the
class weight derived from training labels, capped between 0.5 and 5.

$$
L_{SFT} = \sum_h
\frac{-\sum_t M_{t,h} w_{h,y_{t,h}}
\log \pi_\theta(y_{t,h}\mid x_t,a_{t,<h})}
{\sum_t M_{t,h} w_{h,y_{t,h}}}.
$$

The implementation skips heads without valid labels; it does not divide by an
empty denominator. It sums per-head means so sparse ACK labels are not diluted
by the larger number of labelled decisions on another head. No ASR transcription
loss or LLM next-token loss is optimized here.

**Datasets:** synthetic rule demonstrations, instrumented runtime action traces,
and appropriately annotated human floor/ACK examples after preprocessing.
**Code:** [losses.py](../script/policy/losses.py), `sft_loss()`;
[trainer.py](../script/policy/trainer.py), `run_training()`.

```bash
uv run --extra policy python -m script.prepare_policy_data \
  --synthetic 24 --output runs/stage2/data
uv run --extra policy python train.py --config configs/stage2.yaml
```

An SFT epoch is a shuffled DataLoader pass over the training episodes. The
initial normalizer is fitted on this split and reused by subsequent stages.

## 6. Step C — Window Likelihood (WL)

**What it looks like:** annotate a range of acceptable stopping times instead of
requiring the model to select one exact frame. A real correction has a positive
stop window. A listener acknowledgement can have a negative stop window, where
the assistant should continue. These are policy event targets, not ASR tokens.

Let `p[t]` be the masked probability of the desired event at tick `t` on the
causal still-speaking path. For `objective: yield`, it is `P(YIELD)`. For
`objective: stop`, it is `P(PAUSE) + P(YIELD)`.

$$
S_W = \prod_{t\in W}(1-p_t),\qquad
P(\text{event in }W)=1-S_W.
$$

$$
L_{WL}^{positive}=-\log(1-S_W),\qquad
L_{WL}^{negative}=-\log S_W.
$$

The code evaluates positive likelihood by summing **first-hit paths in log
space**, equivalent to the expression above but retaining useful gradients for
very unlikely events. Temporarily illegal hazards are excluded. Window losses
are averaged with annotation-confidence weights.

Optional latency shaping uses the expected normalized first-hit position,
conditioned on an event occurring within the window. `latency_weight=0.0` disables
that term in the default profile. The stage's combined objective is:

$$
L_{SFT+WL}=L_{SFT}+\alpha L_{WL},\qquad \alpha=0.5\text{ by default}.
$$

**Datasets:** supervised episodes plus separate hold-path episodes with event
windows. Synthetic preparation supplies both. Human/runtime windows need actual
annotation and a valid still-speaking path; naming an episode `hold` does not
make an incompatible path valid. Negative `stop` windows discourage unwanted
pauses as well as unwanted permanent yields.

**Code:** [losses.py](../script/policy/losses.py), `window_likelihood()`;
[dataset.py](../script/policy/dataset.py), `validate_episode()`;
[trainer.py](../script/policy/trainer.py), the `sft-wl` branch.

```bash
uv run --extra policy python train.py --config configs/stage2.yaml \
  --objective sft-wl --initial runs/stage2/sft/best --output runs/stage2/wl
```

## 7. Step D — GRPO with verifiable rewards (RLVR)

RLVR describes the **reward source**: deterministic checks of simulated events
and outcomes. GRPO describes the **optimization algorithm**. The current
implementation is a recurrent, multi-action controller adaptation.

**What a training group looks like:**

1. Choose one scenario from the training manifest.
2. Reset the environment and GRU hidden state for each of `G=8` trajectories.
3. Keep the behavior policy weights and exogenous scenario/latency seed fixed
   across the group; sample independent legal actions.
4. Let each action change subsequent queue, generation and playback state.
5. Record observations, actions and old joint log probabilities; calculate rewards.
6. Recompute complete recurrent trajectories for two optimizer updates by default.
   The stored old probabilities remain fixed throughout these updates.

### Joint policy probability

$$
\ell_{i,t}=\sum_{h\;\mathrm{not\ forced}}
\log\pi_\theta(a_{i,t,h}\mid x_{i,t},a_{i,t,<h}).
$$

The same conditional masks are used for sampling and recomputation. A greedy
prediction from the live shadow UI is not treated as stochastic RL behavior data.

### Group advantage and clipped actor loss

$$
A_i=\frac{R_i-\operatorname{mean}(R)}
{\operatorname{std}_{population}(R)+10^{-6}},\qquad
\rho_{i,t}=\exp(\ell^{new}_{i,t}-\ell^{old}_{i,t}).
$$

$$
L_{actor}=-\frac{1}{G}\sum_i\frac{1}{N_i}
\sum_{t\;\mathrm{valid}}
\min\left(\rho_{i,t}A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right),
\quad\epsilon=0.2.
$$

`N_i` counts valid decision steps with at least one non-forced head. The code
clamps log ratios to `[-20,20]` before exponentiation for numerical stability.
Equal rewards produce zero group advantage; no fictitious reward noise is added.

### KL regularization and the actual total objective

The frozen SFT+WL policy is the reference. At each recorded head prefix, the code
computes exact categorical `KL(current || reference)` over the same legal choices,
then sums across heads and averages over valid decision steps.

$$
L_{GRPO}=L_{actor}+\beta L_{KL}+\alpha L_{WL,anchor},
\qquad \beta=0.02,\quad\alpha=0.5\text{ by default}.
$$

The WL anchor batch comes from training hold-path episodes. It supplies a direct
timing gradient even when the sampled group's advantages are all zero. There is
no SFT auxiliary term in the current RL branch. Reference-head KL is evaluated
at visited prefixes, rather than enumerating every possible joint action prefix.

### Current synthetic reward

The implemented score is:

```text
R =  2.00 × timely_stop
   - 2.00 × missed_stop
   - 2.00 × false_stop
   - 1.00 × premature_emit
   + 2.00 × context_updated
   - 0.05 × wasted_drafts
   + 0.50 × appropriate_ack
```

| Component | Current verifier meaning |
|---|---|
| `timely_stop` | A correction scenario stops audible simulated output within ticks 3–12 inclusive |
| `missed_stop` | A correction has no stop within that range |
| `false_stop` | Counts audible stops in acknowledgement or hesitation scenarios |
| `premature_emit` | Counts answer emissions before the scripted user speech end |
| `context_updated` | An emission uses the final requested transcript revision after speech ends; it is not a free-form answer-quality judgment |
| `wasted_drafts` | Despite its name, currently counts every draft/revision request as a small compute-cost proxy, not measured wasted LLM tokens |
| `appropriate_ack` | A question scenario acknowledges during its scripted long-speaking interval |

These checks concern abstract runtime transitions. They do not measure empathy,
naturalness, physical speaker-stop latency or whether a generated London answer
is factually correct. The simulator uses fixed exogenous user scripts; it does
not supply action-dependent human reactions.

**Dataset/environment:** `synthetic_abstract_runtime` scenarios in the **train**
manifest, plus training WL anchors. Current RL rejects semantic-feature schemas
and manifests without synthetic scenarios. A current RL “epoch” is **one group
from one scenario**, followed by `update_epochs` updates; it is not a pass over
all dataset episodes. This differs from an SFT/WL epoch.

**Code:** [trainer.py](../script/policy/trainer.py) (`collect_trajectory`, RL branch
of `run_training`); [losses.py](../script/policy/losses.py) (`group_advantages`,
`clipped_actor_loss`); [probability.py](../core/policy/probability.py)
(`distribution`, `categorical_kl`); [rollout.py](../script/policy/rollout.py)
(`SyntheticEnvironment.step`, `SyntheticEnvironment.rewards`).

```bash
uv run --extra policy python train.py --config configs/stage2.yaml \
  --objective grpo --initial runs/stage2/wl/best --output runs/stage2/grpo
```

## 8. Optional alternative — PPO with a value head

**What it looks like:** start from the same SFT+WL actor, add a scalar value head,
and collect trajectories with old action probabilities and old values. A critic
estimates return; GAE supplies the actor's advantage instead of group-normalized
trajectory reward. The current collector still uses the same synthetic groups.

For true-terminal flag `d[t]` and truncation flag `u[t]`:

$$
\delta_t=r_t+\gamma(1-d_t)V_{old}(s_{t+1})-V_{old}(s_t),
$$

$$
\hat A_t=\delta_t+\gamma\lambda(1-d_t)(1-u_t)\hat A_{t+1},
\qquad \gamma=0.99,\quad\lambda=0.95.
$$

True terminals do not bootstrap. Truncations can bootstrap their final next
value but stop the advantage recursion from crossing into another episode.
Padding resets the recursion. Actor advantages are normalized over valid
decision steps.

Let `Vclip = Vold + clip(Vnew - Vold, -0.2, 0.2)` and
`return_target = unnormalized_GAE + Vold`. The value objective is:

$$
L_{value}=\operatorname{mean}_{valid}
\max\left((V_{new}-\hat R)^2,(V_{clip}-\hat R)^2\right).
$$

The trainer's complete PPO objective is:

$$
L_{PPO}=L_{actor}(\hat A_{normalized})+0.5L_{value}
+\beta L_{KL}+\alpha L_{WL,anchor}.
$$

The actor uses the same clipped ratio helper as GRPO. Critic loss is evaluated
on the trainer's valid non-forced decision-step mask. The current synthetic
collector places the **whole scenario reward at the final tick** and zeros at
earlier ticks. Its defined conversation end is a true terminal. The GAE helper
supports truncations, but this smoke environment is not a dense live-reward PPO
benchmark. `gamma`, GAE `lam` and clipping have helper defaults; they are not
exposed as fields in the current training YAML.

**Dataset/environment:** the same training-split synthetic scenarios and WL
anchors as GRPO. **Code:** [model.py](../core/policy/model.py) (`value` head),
[losses.py](../script/policy/losses.py) (`generalized_advantages`, `ppo_loss`),
and [trainer.py](../script/policy/trainer.py) (PPO collection/update branch).

```bash
uv run --extra policy python train.py --config configs/stage2.yaml \
  --objective ppo --initial runs/stage2/wl/best --output runs/stage2/ppo
```

## 9. Configuration, checkpoints and evaluation

The root [train.py](../train.py) calls [script/train.py](../script/train.py).
The CLI reads one [configs/stage2.yaml](../configs/stage2.yaml), validated by
[TrainingSettings](../script/policy/settings.py). `--objective`, `--initial`
and `--output` override those settings. Defaults are CPU, seed 42, two CPU
threads, hidden width 256, two GRU layers, batch size 16 and five epochs.
AdamW uses learning rate `3e-4`; gradients are clipped to norm 1.

`hidden_size` and `layers` initialize a fresh model. When continuing from a
checkpoint, its architecture and normalizer are loaded. The trainer preserves
the original split hash and refuses an output directory identical to the input
checkpoint. Use separate output directories for experiments and retain reference
artifacts.

| Artifact | Contents |
|---|---|
| `best/policy.pt`, `latest/policy.pt` | Controller state dict; no specialist weights |
| `best/policy.json`, `latest/policy.json` | Schema/action hashes, architecture, normalizer, checksum, seed, settings, split hash, reference checksum and class weights |
| `metrics.json` | Per-epoch training loss, validation confusion/F1, calibration, window metrics; RL also reports rewards, KL, clip fraction and interaction counts |
| `training-config.json` | Resolved settings |
| `optimizer.pt` | Optimizer and Torch RNG snapshot; full experiment resume is not implemented |

Validation uses recorded head prefixes and unweighted supervised loss for its
reported SFT metric. Checkpoint selection minimizes:

```text
1 - mean(validation macro-F1 over heads with labels)
  + 0.001 × validation SFT loss
  + window_weight × validation WL loss   # objectives after SFT only
```

Dataset split, feature/action schema and weight checksums are validated on load.
Run the held-out benchmark without refitting normalization:

```bash
uv run --extra policy python -m benchmarks.stage2 \
  --checkpoint runs/stage2/wl/best \
  --manifest runs/stage2/data/manifest.json \
  --output runs/stage2/benchmark.json
```

The benchmark defaults to `test`; it separately reports offline labels and
matched synthetic rollouts. A successful optimizer run is not evidence of a
better conversation policy. The earlier experimental synthetic checkpoint
missed held-out interruptions and underperformed the masked rule baseline.

Use [shadow mode](stage2-usage.md#shadow-mode-and-experimental-control) before
explicit learned control. The rules continue controlling audio while GRU
proposals are recorded. Real-dialogue quality, richer interactive training,
large-scale experiments and deployment promotion belong to subsequent validation
and the [Stage 3 plan](Stage_03_RL_Training_Benchmark_Deployment.md).

## 10. Code reference map

| Responsibility | File | Main symbol |
|---|---|---|
| GRU architecture and optional critic | [core/policy/model.py](../core/policy/model.py) | `DuplexPolicy` |
| Head vocabulary and action encoding | [core/policy/actions.py](../core/policy/actions.py) | `VOCABULARY`, `Decision` |
| Causal features and missingness | [core/policy/observations.py](../core/policy/observations.py) | `ObservationSchema`, `observe` |
| Conditional legal actions | [core/policy/masks.py](../core/policy/masks.py) | `action_context`, `head_mask` |
| Shared action sampling/log probabilities | [core/policy/probability.py](../core/policy/probability.py) | `distribution` |
| Reference KL | [core/policy/probability.py](../core/policy/probability.py) | `categorical_kl` |
| Supervised action loss | [script/policy/losses.py](../script/policy/losses.py) | `sft_loss` |
| Window Likelihood and timing shaping | [script/policy/losses.py](../script/policy/losses.py) | `window_likelihood` |
| Group-relative advantage | [script/policy/losses.py](../script/policy/losses.py) | `group_advantages` |
| GRPO/PPO clipped actor objective | [script/policy/losses.py](../script/policy/losses.py) | `clipped_actor_loss` |
| Terminal-aware GAE and PPO value loss | [script/policy/losses.py](../script/policy/losses.py) | `generalized_advantages`, `ppo_loss` |
| Optimizer, stage selection and metrics | [script/policy/trainer.py](../script/policy/trainer.py) | `run_training`, `evaluate` |
| Stochastic recurrent collection | [script/policy/trainer.py](../script/policy/trainer.py) | `collect_trajectory` |
| Synthetic dynamics and reward terms | [script/policy/rollout.py](../script/policy/rollout.py) | `SyntheticEnvironment`, `rewards`, `demonstration` |
| Synthetic preparation / trace export | [script/prepare_policy_data.py](../script/prepare_policy_data.py) | `synthetic_dataset`, `export_trace` |
| Human stereo preprocessing | [script/policy/preprocess.py](../script/policy/preprocess.py) | `collect_dialogue` |
| Dataset validation, splits and batching | [script/policy/dataset.py](../script/policy/dataset.py) | `validate_episode`, `assign_splits`, `PolicyDataset`, `collate` |
| Normalization and checkpoint I/O | [core/policy/checkpoint.py](../core/policy/checkpoint.py) | `Normalizer`, `save_checkpoint`, `load_checkpoint` |
| Live/shadow policy integration | [core/policy/interface.py](../core/policy/interface.py) | `PolicyController`, `create_policy` |
| Held-out evaluation entrypoint | [benchmarks/stage2.py](../benchmarks/stage2.py) | `main`, `simulated_comparison` |
| Loss and pipeline regression tests | [tests/policy/](../tests/policy/) | `test_learning.py`, `test_data.py`, `test_contracts.py`, `test_training.py` |
