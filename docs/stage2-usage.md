# Stage 2 controller learning

See [the training guide](training.md) for the architecture, named datasets,
stage-wise loss equations, reward terms and source-code map.

The existing demo uses rules by default. The optional learned controller produces
the same four-head `Decision` and uses the existing dispatcher, specialist workers
and playback boundary. ASR, LLM, TTS and the optional semantic encoder stay frozen.
Stage 2 includes small-controller algorithms and a synthetic environment; Stage 3
interactive training, production promotion and real-user gains are not claimed.

## Synthetic feasibility run

Run from the repository root with Python 3.12 and uv. The `policy` extra installs
PyTorch without requiring the full speech-model stack. There is one training
configuration; outputs remain under ignored `runs/`.

```bash
uv run --extra policy python -m script.prepare_policy_data \
  --synthetic 24 --output runs/stage2/data
uv run --extra policy python train.py --config configs/stage2.yaml
uv run --extra policy python train.py --config configs/stage2.yaml \
  --objective sft-wl --initial runs/stage2/sft/best --output runs/stage2/wl
uv run --extra policy python train.py --config configs/stage2.yaml \
  --objective grpo --initial runs/stage2/wl/best --output runs/stage2/grpo
uv run --extra policy python -m benchmarks.stage2 \
  --checkpoint runs/stage2/wl/best --manifest runs/stage2/data/manifest.json
```

Optional PPO comparison:

```bash
uv run --extra policy python train.py --config configs/stage2.yaml \
  --objective ppo --initial runs/stage2/wl/best --output runs/stage2/ppo
```

`configs/stage2.yaml` controls CPU/CUDA training, architecture, seeds and budgets.
CPU is the default. These synthetic episodes contain scripted ASR arrivals,
abstract draft/audio delays and known scenario goals. They are not recordings or
speech-quality measurements. The default schema is explicitly a telemetry-only
baseline. It cannot demonstrate the quality of a semantically trained controller.

Each scenario has independent rules and hold-path episodes, grouped together in
one split. Conversation, connected speaker, voice and scenario-family identities
cannot cross splits. Synthetic family variants provide held-out timing cases.
Full-Duplex-Bench sources are rejected outside the test split. The Stage 1 four
tone fixtures remain infrastructure tests and are not relabelled as human data.

## Checkpoints and evaluation

`best/` and `latest/` contain `policy.pt` and `policy.json`. Metadata includes the
feature names/hash, action vocabulary/hash, architecture, train-only normalizer,
dataset split hash, seed and training settings. Weights have a checksum and load
with `weights_only=True`. Incompatible checkpoints fail before microphone capture.
Optimizer and Torch RNG snapshots are saved separately; full experiment resume is
not implemented. Repeatability is checked on CPU, not promised across devices.

Reports include per-head confusion/F1, calibration, event-window confusion and
likelihood. Offline head metrics condition on recorded preceding heads; autonomous
synthetic rollouts are reported separately. Missing classes have explicit counts.
Checkpoint selection uses validation macro F1 and, after SFT, the window objective.
The benchmark defaults to the untouched test split and uses saved normalization.

GRPO samples a complete group from one training-split scenario before updating.
It stores old joint log probabilities and recomputes full recurrent trajectories
on repeated updates. Legal categorical KL uses the immutable SFT+WL reference.
Equal-reward groups have zero group advantage; WL auxiliary gradients remain.
Reward components describe synthetic stopping, premature emission, context
revision, scripted acknowledgements and draft costs. They do not measure empathy
or free-form answer quality. PPO uses terminal-aware GAE with truncation support;
the small environment's defined conversation end is a true terminal. Both use
matched per-group user/latency seeds and report environment interaction counts.
Counterfactual human reactions, tool rewards and live RL belong to later work.

## Record current runtime observations

```bash
uv run python inference.py --set policy.record=true
```

Add the same setting to a normal real-model UI launch to collect real runtime
timings. Recording adds `policy-schema.json` and `policy-records.jsonl` alongside
the unchanged Stage 1 telemetry. Every policy tick includes the causal values,
presence bits, availability times, capture index, conditional action context,
decision, masks and supervision validity. Acoustic-onset pauses outside the 80 ms
clock are recorded as overrides; they are not sampled policy likelihoods.
Greedy live predictions are not treated as stochastic GRPO behavior probabilities.

Export several independently sourced traces using a private JSON list:

```json
[
  {
    "episode_id": "conversation-a",
    "trace": "runs/your-trace-directory",
    "conversation_id": "conversation-a",
    "speakers": ["your-stable-speaker-id"],
    "scenario_family": "your-scenario-family",
    "voices": [],
    "source": "your-consented-runtime-collection",
    "source_kind": "runtime",
    "license": "your-actual-access-and-use-terms"
  }
]
```

Use stable identities for repeated people/conversations. At least three
independent connected groups are required; do not invent identities to force a
split. Supply the actual source and rights metadata.

```bash
uv run python -m script.prepare_policy_data --sources data/private/sources.json \
  --output data/private/policy-data
```

NPZ episodes and event JSON files have checksums. Loaders preserve contiguous
windows, burn-in and sequence lengths; padding and burn-in are excluded from every
loss. Unknown labels use `-1` plus a false head-valid bit. Conditional masks are
recomputed using the actual labelled head prefix. Normalization uses present
training features only, and absent features remain neutral with a false flag.

## Licensed two-channel recordings

The source manifest can instead contain `source_kind: human`, an aligned stereo
`audio` path, exactly two stable `speakers`, and `user_channel: 0` or `1`.
Use actual license metadata and a pinned real ASR runtime configuration:

```bash
uv run --extra models python -m script.prepare_policy_data \
  --sources data/private/dialogues.json --runtime-config your-pinned-runtime.yaml \
  --output data/private/policy-data
```

Tracks must already share a sample clock. Nonzero offsets/drift require explicit
prealignment and are rejected here. The importer preserves both tracks, silence
and overlap, resamples continuously, and paces real ASR input at 20 ms capture /
80 ms policy intervals. It saves ASR arrival events, backend/revision, actual
processing duration and EOF padding. Backpressure times out explicitly. Late EOF
ASR events are retained but cannot enter earlier observations.

Partner activity comes from the separate played track, not assumed diarization.
Human recordings supply no model draft, pending PCM or compute observations;
those feature slots are marked absent. Point `labels` use `tick`, integer `head`
(0 floor or 3 ACK), integer `action`, `confidence`, and `provenance`. Labels below
0.5 confidence are excluded. The original annotations remain in a separate
checksummed file and never enter the observation builder. Generation/emission
labels require instrumented runtime or simulator data.

Event records use `[start_tick, end_tick)` and annotation provenance. WL events
also specify `objective: stop` (PAUSE or YIELD) or `objective: yield`, and
`want_event`. They require `path: hold`: a genuinely still-speaking observation
path throughout the window. Traces with executed floor interventions inside it
are rejected. Do not mark post-yield recordings as hold paths. Future annotations
may provide targets but cannot provide policy features.

Nemotron has no semantic-VAD heads or verified word alignment in this adapter.
Kyutai Step/Word/EndWord/Marker arrivals are preserved when that backend is chosen.
Missing provider capabilities get false validity, not invented probabilities.
Private recordings, transcripts, manifests and derived data remain license-scoped.
No licensed corpus is bundled or downloaded by these commands.

## Optional frozen semantic features

Prepare a selected native HF text encoder once; cached files are reused:

```bash
uv run --extra models python -m script.prepare_policy_encoder \
  --model-id sentence-transformers/all-MiniLM-L6-v2 --dimension 384
```

The command prints pinned policy settings to place in the runtime profile used
for collection and preprocessing. The encoder uses masked mean pooling and L2
normalization, bounded to 128 tokens per request and 2,048 characters per channel.
Dimensions below the encoder width select a prefix before normalization; that is
an explicit experimental compression, not a validated replacement for the full
embedding. The model ID, revision and pooling version enter the feature hash.
See the [encoder's official model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

User text, draft and confirmed played text are encoded asynchronously. Results
are accepted only for the current generation and text key, with their actual
availability time. Queues and the 64-entry embedding cache are bounded. Encoder
threads use inference mode and join before model release. Training datasets and
live checkpoints must use the same semantic schema. Synthetic RL currently
supports the telemetry schema only; it fails explicitly on semantic checkpoints.

## Shadow mode and experimental control

```bash
uv run --extra ui --extra models python inference.py --ui \
  --set policy.type=gru --set policy.mode=shadow \
  --set policy.checkpoint=runs/stage2/wl/best
```

The existing model picker and microphone flow stay the same. Shadow mode records
GRU proposals while rules control audio. Only an explicit `policy.mode=control`
lets the learned floor head replace the automatic onset pause. The existing
dispatcher still executes decisions, while generation rejection, ASR progress,
buffer bounds, interruption metadata and emergency stop remain runtime contracts.
Synthesis can be paused before its first PCM. Conditional masks prevent emitting
an invalidated draft or combining answer emission with conflicting ACK audio.

A runtime inference failure records `policy_fallback` and returns to rules for
the session. A bad checkpoint fails startup. The GRU hidden state is session-owned
and reset on close. Synthetic checkpoints are experimental artifacts; start in
shadow mode and validate against licensed/consented data before enabling control.
