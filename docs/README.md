# ADSD implementation backlog (v2)

For a concept-first explanation of the Stage 1 architecture, read
[Building a voice assistant that can listen while it speaks](stage1-full-duplex-blog.md).
The illustrated article explains the specialist pipeline and its coordination rules.

Default: Kyutai STT 1B via Rust/Candle, VAP + fast VAD, frozen LFM3-1.7B, Pocket TTS, and an external multi-head policy trained with SFT → Window Likelihood → GRPO/RLVR (PPO comparison).

Start with Stage 1 and use story acceptance criteria as merge gates. `local-kyutai.example.yaml` is an illustrative app configuration, not a runnable upstream server config. The original synthetic training reference ZIP is unchanged and not included here; these guides do not claim to provide a completed live system.

- [Stage 1: Stage 01 Specialist Models and Runtime](Stage_01_Specialist_Models_and_Runtime.md)
- [Stage 2: Stage 02 Duplex Policy and Learning](Stage_02_Duplex_Policy_and_Learning.md)
- [Stage 2 implementation, commands and limitations](stage2-usage.md)
- [Training: architecture, datasets, losses and code references](training.md)
- [Stage 3: Stage 03 RL Training Benchmark Deployment](Stage_03_RL_Training_Benchmark_Deployment.md)
- [Stage 4: Stage 04 Advanced Strategies](Stage_04_Advanced_Strategies.md)
