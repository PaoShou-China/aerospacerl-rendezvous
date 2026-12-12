# Engineering, Acceleration, and Bug-Prevention Notes

Distilled from the main [AerospaceRL Benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) ICML suite and TAES companion papers to keep single-GPU and cloud-GPU training fast, bug-free, and scientifically decisive.

## 1. Two-Phase Experimental Discipline (Never Waste GPU Hours)
1. **Phase A — Single-Seed Fast Iteration & Online Diagnosis:**
   - Calibrate task difficulty across a physically realistic, literature-backed ladder (`T0` nominal -> `T1` moderate disturbance -> `T2` severe stress) so methods are cleanly separated (**neither all 100% nor all near 0%**).
   - Tune RL hyperparameters (`PPO`, `FlashSAC`, `BC-Stable`, `Residual`) and iterate the proposed mechanism on a single seed until the method shows a **clear, decisive advantage** across primary aerospace metrics.
   - Run parallel sweeps (`tmux` workers) to keep GPU utilization near 100% on local (`ssh desktop`) or cloud GPUs (e.g., RTX 4090 / 5090 / 6000D).
2. **Phase B — Multi-Seed Frozen Evaluation:**
   - Only launch full multi-seed (e.g., 5-seed) formal runs after single-seed performance, difficulty separation, and bug-freedom are confirmed.

## 2. Single-GPU Acceleration (`performance=True` & Learner Tuning)
- **CUDA Graph Acceleration (Genesis rigid-body tasks):** Pass `performance=True` to enable Genesis monolith contact kernels + segmented CUDA Graph replay (**~6x wall-clock speedup**, e.g., Rocket-Landing PPO iteration drops from ~63 s to ~10 s).
- **Off-Policy / Learner Speedups:** Use `AdamW(..., fused=True, weight_decay=1e-4)`, in-place `_foreach_lerp_` target updates, zero unnecessary host-device sync inside inner loops, and Cosine LR decay to prevent late-stage Q-value drift.

## 3. Critical Correctness Pitfalls (Audit Before Long Runs!)
1. **In-Place Observation Buffer Overwrite (`.clone()`):** `env.step()` overwrites internal observation tensors in-place. Always `.clone()` observations before writing to replay buffers or causal history windows; otherwise off-policy transitions silently degenerate into `s_t == s_{t+1}`.
2. **True Termination vs. Timeout Truncation (`true_done`):** Always mask timeout truncations when bootstrapping (`true_done = term & ~trunc`).
3. **PPO Entropy Explosion:** Monitor policy entropy on continuous high-DOF action spaces (e.g., 7-D rocket, 8-D VTOL); excessive `entropy_coef` can dwarf `pg_loss` and drive actions into random saturation.
4. **BC-to-RL Policy Collapse (`BC-Stable`):** Naive `BC -> PPO` fine-tuning suffers from critic-actor mismatch. Use **Critic Warmup + KL Anchoring** (`BC-Stable`) to preserve expert priors during RL fine-tuning.
5. **Return Field Name in `FirstEpisodes.report()`:** The official upstream evaluator reports `mean_episode_return` (not `mean_return`).
6. **LaTeX Package Conflict:** Never load `stfloats` alongside `dblfloatfix` in `manuscript/main.tex` (use `dblfloatfix` only).
