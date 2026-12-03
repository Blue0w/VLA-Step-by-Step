<div align="center">

<img src="assets/logo.png" width="720" alt="VLA Step by Step" />

[![简体中文](https://img.shields.io/badge/语言-简体中文-lightgrey.svg)](README.md) [![English](https://img.shields.io/badge/Lang-English-blue.svg)](README_EN.md)

**Build, train, and simulate your own Vision-Language-Action (VLA) model from scratch — a hands-on embodied AI tutorial accessible even without an AI background.**

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Progress](https://img.shields.io/badge/Progress-Ch00--Ch07%20Ready-brightgreen.svg)](#-roadmap--colab-labs)
[![Hardware](https://img.shields.io/badge/Ch01--Ch07-Free%20Colab%20CPU-orange.svg)](#-roadmap--colab-labs)
[![Target](https://img.shields.io/badge/Training%20Target-Single%20RTX%204090-purple.svg)](docs/project_structure.md)

<br>

<img src="chapters/01_environment/media/libero90-red-mug-left.gif" width="420" alt="Robotic arm picking up a red mug and placing it on the left plate in LIBERO" />

*End goal: feed camera frames and a text instruction (`"put the red mug on the left/right plate"`) so the robot arm understands left vs. right and completes the pick-and-place task in LIBERO.*

</div>

---

## ✨ Why This Repo?

Most VLA resources either stay at high-level paper summaries or throw thousands of lines of monolithic model code at you. **VLA-Step-by-Step** follows a **"visual intuition first → modular PyTorch code → closed-loop training"** path:

- **🎯 One Concrete End-to-End Task**: Everything centers on LIBERO's red mug task—swapping just one word (`left` vs. `right`) verifies whether the model actually sees the scene and follows language.
- **💻 Zero-GPU Friendly (Ch01–Ch07)**: No GPU required to build and inspect the full model! Every module through end-to-end policy assembly runs on **free Google Colab (CPU)** or a regular laptop in one click.
- **🔍 Inspect Every "Black Box" Visually**: From edge-detection kernels and `8 × 8` visual token grids to word/position heatmaps and `73 × 73` multimodal attention overlays—every stage produces plots you can verify by eye.
- **🧱 Clean, Modular Engineering Code**: Reusable modules live in [`src/vla_step/`](src/vla_step) (English docstrings & English terminal logs/plots) and are imported directly across labs, culminating in a trainable policy.

> **Language Note**: Chapter notes (`chapters/*/*.md`) and Colab instructions are currently written in Chinese (easy to read with browser translation), while all Python modules, docstrings, terminal logs, and generated figures in [`src/vla_step/`](src/vla_step) and `lab/demo.py` are in English.

---

## 🗺️ Roadmap & Colab Labs

> **Current Status**: **Chapters 00–07** (notes, Colab/local labs, and core modules through end-to-end `VLAPolicy` assembly) are **complete and runnable**. **Chapters 08–09** (single-RTX-4090 behavior cloning and closed-loop evaluation) are under active development.

| Ch | Topic | Status | Notes (ZH) | Lab Guide (ZH) | Run Online |
| --- | --- | --- | --- | --- | --- |
| **00** | What is a VLA & Overall Data Flow | ✅ Ready | [VLA是什么](chapters/00_overview/VLA是什么.md) | — | — |
| **01** | Physics Engine, Sim Env & Demo Data | ✅ Ready | [仿真环境与演示数据](chapters/01_environment/仿真环境与演示数据.md) | [Lab Guide](chapters/01_environment/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/01_environment/lab/colab.ipynb) |
| **02** | Action Spaces, FK/IK & Action Chunks | ✅ Ready | [机械臂动作](chapters/02_action/机械臂动作.md) | [Lab Guide](chapters/02_action/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/02_action/lab/colab.ipynb) |
| **03** | HDF5 Trajectories, Samples & Normalization | ✅ Ready | [数据集与样本构造](chapters/03_dataset/数据集与样本构造.md) | [Lab Guide](chapters/03_dataset/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/03_dataset/lab/colab.ipynb) |
| **04** | Vision Encoder: RGB to `8 × 8` Spatial Tokens | ✅ Ready | [视觉编码](chapters/04_vision/视觉编码.md) | [Lab Guide](chapters/04_vision/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/04_vision/lab/colab.ipynb) |
| **05** | Language Encoder: Tokens, Pos Emb & Mask | ✅ Ready | [语言编码](chapters/05_language/语言编码.md) | [Lab Guide](chapters/05_language/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/05_language/lab/colab.ipynb) |
| **06** | Q/K/V Self-Attention & 73-Token Fusion | ✅ Ready | [注意力与多模态融合](chapters/06_attention/注意力与多模态融合.md) | [Lab Guide](chapters/06_attention/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/06_attention/lab/colab.ipynb) |
| **07** | Action Queries, Action Head & `VLAPolicy` | ✅ Ready | [策略与动作头](chapters/07_policy/策略与动作头.md) | [Lab Guide](chapters/07_policy/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/07_policy/lab/colab.ipynb) |
| **08** | Behavior Cloning Loss & RTX 4090 Training | 🚧 WIP | [Planned](chapters/08_training/README.md) | — | — |
| **09** | Closed-Loop Sim Eval & Language Control | 🚧 WIP | [Planned](chapters/09_evaluation/README.md) | — | — |

---

## 🧩 Data Flow & Reusable Modules

All core model and environment modules live in [`src/vla_step/`](src/vla_step) (Chapters 01–07 modules are already implemented):

```text
Camera RGB (B, 128, 128, 3) ──▶ vision.py    ──▶ Vision Tokens (B, 64, D)
Instruction (str)           ──▶ language.py  ──▶ Language Tokens (B, L, D) + padding_mask
Robot State (B, 8)          ──▶ fusion.py    ──▶ State Token (B, 1, D)
                                   │
                                   ▼  attention.py + fusion.py
                      Trimodal Attention Fusion (B, 64+L+1, D)
                                   │
                                   ▼  (Ch07–Ch09: Action Head & Closed-Loop Eval)
                      Continuous Action Chunk (B, K, 7) ──▶ environment.py
```

See [Project Structure](docs/project_structure.md) for detailed file responsibilities and conventions.

---

## 🚀 Quick Start

- **Option 1 — Free Google Colab (Recommended)**: Click any **Open In Colab** badge in the table above, select a **CPU** runtime, and click **Run all**.
- **Option 2 — Run Locally**:
  ```bash
  git clone https://github.com/Blue0w/VLA-Step-by-Step.git
  cd VLA-Step-by-Step
  pip install -e .
  ```
  Each chapter's `experiment.md` includes local dependency installation and CLI commands.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE). If you find this tutorial helpful, feel free to ⭐ **Star** the repo to follow Chapters 07–09!
