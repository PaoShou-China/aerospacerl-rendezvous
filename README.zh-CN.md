# 推力器故障与禁入区约束下的自主轨道交会物理自适应安全残差学习

**Physics-Adaptive Safe Residual Learning for Autonomous Orbital Rendezvous Under Thruster Faults and Keep-Out Constraints**

<p align="center">
  <a href="https://github.com/PaoShou-China/aerospace-rl-benchmark"><img src="https://img.shields.io/badge/上游基准-AerospaceRL-00549d?style=flat-square" alt="AerospaceRL"></a>
  <img src="https://img.shields.io/badge/任务-Space--Rendezvous-0ea5e9?style=flat-square" alt="Space-Rendezvous">
  <img src="https://img.shields.io/badge/目标期刊-Astrodynamics-163A5F?style=flat-square" alt="Astrodynamics">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?style=flat-square" alt="PyTorch CUDA">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#仓库结构">仓库结构</a> ·
  <a href="experiments/PERFORMANCE_AND_BUGFIX_NOTES.md">加速与避坑指南</a> ·
  <a href="#aerospacerl-系列论文仓库">系列论文</a>
</p>

---

## 项目简介

本仓库包含基于 [AerospaceRL](https://github.com/PaoShou-China/aerospace-rl-benchmark) 开展的 **自主轨道交会物理自适应安全残差学习（PAS-RL）** 实验代码、训练/评测脚本与实验结果，聚焦推力器部分失效故障、导航噪声、非线性二体 + $J_2$ 摄动及嵌套非凸禁入区（KOZ）空心捕获壳约束下的自主交会制导问题。

- **作者单位：** 陈东和、龚钰轩、程林（通信作者）、龚胜平、武迪 — 北京航空航天大学宇航学院。
- **上游基准平台：** [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark)（任务 ID：`rendezvous`）。所有实验严格遵守原始基准动力学、观测/动作接口与成功判据，不做私自修改。

## 快速开始

```bash
# 1. 安装上游 AerospaceRL 基准平台
git clone https://github.com/PaoShou-China/aerospace-rl-benchmark.git
cd aerospace-rl-benchmark && pip install -r requirements.txt && cd ..

# 2. 克隆本论文实验仓库
git clone https://github.com/PaoShou-China/aerospacerl-rendezvous.git
cd aerospacerl-rendezvous

# 3. 运行基线审计、PAS-RL 训练/评测与图表生成
python experiments/scripts/audit_baselines_stage0.py
python experiments/scripts/eval_suite.py
python experiments/scripts/generate_figures.py
```

> **单卡提速与关键避坑指南：** 详见 [experiments/PERFORMANCE_AND_BUGFIX_NOTES.md](experiments/PERFORMANCE_AND_BUGFIX_NOTES.md)。

## 仓库结构

```text
aerospacerl-rendezvous/
└── experiments/       # PAS-RL 方法实现、训练/评测脚本、配置、实测产物与绘图工具
```

## AerospaceRL 系列论文仓库

| 仓库 | 研究内容 | 目标刊物 / 定位 |
|---|---|---|
| [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) | 10 任务 GPU 并行航空航天控制统一基准平台 | 基准总平台（ICML） |
| [PaoShou-China/aerospacerl-rocket-landing](https://github.com/PaoShou-China/aerospacerl-rocket-landing) | 不可观测风切变与三维湍流下的可回收火箭垂直着陆 | Astrodynamics |
| [PaoShou-China/aerospacerl-missile-intercept](https://github.com/PaoShou-China/aerospacerl-missile-intercept) | 雷达罩误差、寻的头滞后与角速率饱和下的 6-DoF 制导控制一体化 | Astrodynamics |
| [PaoShou-China/aerospacerl-quadplane-vtol](https://github.com/PaoShou-China/aerospacerl-quadplane-vtol) | 强风与气动不确定性下的无模式切换复合翼 VTOL 控制分配 | IEEE TAES |
| [PaoShou-China/aerospacerl-quadx-track](https://github.com/PaoShou-China/aerospacerl-quadx-track) | 实体遮挡与部分可观测下的无人机信念感知主动目标跟踪 | IEEE TAES |
| [PaoShou-China/aerospacerl-rendezvous](https://github.com/PaoShou-China/aerospacerl-rendezvous) | 推力器故障与禁入区约束下的自主轨道交会物理自适应安全残差学习 | Astrodynamics |
