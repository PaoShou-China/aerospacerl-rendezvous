# Physics-Adaptive Safe Residual Learning for Autonomous Orbital Rendezvous Under Thruster Faults and Keep-Out Constraints

<p align="center">
  <a href="https://github.com/PaoShou-China/aerospace-rl-benchmark"><img src="https://img.shields.io/badge/Upstream-AerospaceRL-00549d?style=flat-square" alt="AerospaceRL"></a>
  <img src="https://img.shields.io/badge/Task-Space--Rendezvous-0ea5e9?style=flat-square" alt="Space-Rendezvous">
  <img src="https://img.shields.io/badge/Target-Astrodynamics-163A5F?style=flat-square" alt="Astrodynamics">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?style=flat-square" alt="PyTorch CUDA">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="experiments/PERFORMANCE_AND_BUGFIX_NOTES.md">Acceleration &amp; Engineering Notes</a> ·
  <a href="#aerospacerl-paper-series">Paper Series</a>
</p>

---

## Overview

This repository contains the experiment code, training/evaluation scripts, and benchmark results for **Physics-Adaptive Safe Residual Learning (PAS-RL)** on autonomous medium-range orbital rendezvous under thruster loss-of-effectiveness faults, navigation noise, nonlinear two-body + $J_2$ gravity, and nested non-convex keep-out zone (KOZ) constraints, built on top of [AerospaceRL](https://github.com/PaoShou-China/aerospace-rl-benchmark).

- **Authors:** Donghe Chen, Yuxuan Gong, Lin Cheng (Corresponding Author), Shengping Gong, Di Wu — School of Astronautics, Beihang University.
- **Upstream Benchmark:** [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) (task id: `rendezvous`). Original task dynamics, observation/action contracts, and success criteria are preserved untouched.

## Quick Start

```bash
# 1. Install upstream AerospaceRL benchmark
git clone https://github.com/PaoShou-China/aerospace-rl-benchmark.git
cd aerospace-rl-benchmark && pip install -r requirements.txt && cd ..

# 2. Clone this paper repository
git clone https://github.com/PaoShou-China/aerospacerl-rendezvous.git
cd aerospacerl-rendezvous

# 3. Run baseline audits, PAS-RL training/evaluation, and figure generation
python experiments/scripts/audit_baselines_stage0.py
python experiments/scripts/eval_suite.py
python experiments/scripts/generate_figures.py
```

> **Acceleration & Engineering Notes:** See [experiments/PERFORMANCE_AND_BUGFIX_NOTES.md](experiments/PERFORMANCE_AND_BUGFIX_NOTES.md) for GPU-parallel training, `obs.clone()` safety, and `true_done` timeout-bootstrapping guidelines.

## Repository Structure

```text
aerospacerl-rendezvous/
└── experiments/       # PAS-RL implementation, training/evaluation scripts, configs, results, plotting utilities
```

## AerospaceRL Paper Series

| Repository | Scope | Venue / Status |
|---|---|---|
| [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) | 10-task GPU-parallel aerospace control benchmark suite | Benchmark Suite (ICML) |
| [PaoShou-China/aerospacerl-rocket-landing](https://github.com/PaoShou-China/aerospacerl-rocket-landing) | Reusable rocket vertical landing under unmeasured wind shear & turbulence | Astrodynamics |
| [PaoShou-China/aerospacerl-missile-intercept](https://github.com/PaoShou-China/aerospacerl-missile-intercept) | 6-DoF integrated guidance and control with seeker lag & saturation | Astrodynamics |
| [PaoShou-China/aerospacerl-quadplane-vtol](https://github.com/PaoShou-China/aerospacerl-quadplane-vtol) | Mode-switch-free quadplane VTOL residual control allocation | IEEE TAES |
| [PaoShou-China/aerospacerl-quadx-track](https://github.com/PaoShou-China/aerospacerl-quadx-track) | Belief-aware active target tracking under occlusions | IEEE TAES |
| [PaoShou-China/aerospacerl-rendezvous](https://github.com/PaoShou-China/aerospacerl-rendezvous) | Physics-adaptive safe residual learning for orbital rendezvous under faults & KOZ | Astrodynamics |
