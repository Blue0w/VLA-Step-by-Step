<div align="center">

<img src="assets/logo.png" width="720" alt="VLA Step by Step" />

[![简体中文](https://img.shields.io/badge/语言-简体中文-blue.svg)](README.md) [![English](https://img.shields.io/badge/Lang-English-lightgrey.svg)](README_EN.md)

**从零手搭你的第一个视觉-语言-动作（VLA）模型 —— 非 AI 专业也能看懂的具身智能动手教程**

*Build, train, and simulate your own Vision-Language-Action (VLA) model from scratch—visual intuition, modular PyTorch code, and free Colab CPU labs.*

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Progress](https://img.shields.io/badge/Progress-Ch00--Ch07%20Ready-brightgreen.svg)](#-学习路线与实验入口)
[![Hardware](https://img.shields.io/badge/Ch01--Ch07-Free%20Colab%20CPU-orange.svg)](#-学习路线与实验入口)
[![Target](https://img.shields.io/badge/Training%20Target-Single%20RTX%204090-purple.svg)](docs/project_structure.md)

<br>

<img src="chapters/01_environment/media/libero90-red-mug-left.gif" width="420" alt="LIBERO 仿真中机械臂抓起红杯放到左盘" />

*终极目标：输入相机画面与一句指令（`"put the red mug on the left/right plate"`），让机械臂在 LIBERO 仿真中听懂左右指令、完成抓取放置。*

</div>

---

## ✨ 这个仓库有什么不一样？

市面上大多数 VLA 资料要么只停留在论文解读，要么一上来就是几千行难以拆解的大模型代码。**VLA-Step-by-Step** 采用「先看直观现象 → 再拆模块代码 → 最后闭环训练」的路线：

- **🎯 一条主线贯通到底**：全程围绕 LIBERO 红杯任务，只把指令里的 `left` 换成 `right`，验证模型是否真的「看懂画面 + 听懂语言」。
- **💻 前 7 章零显卡门槛**：不需要 GPU！所有模块（仿真、动作、数据集、视觉、语言、注意力融合与完整策略装配）均可在 **免费 Colab CPU** 或普通笔记本上一键运行并生成可视化图表。
- **🔍 把“黑盒”画给你看**：从卷积边缘响应、`8 × 8` 视觉网格、词向量位置对比到 `73 × 73` 三模态注意力叠图，每一步都能肉眼验证对不对。
- **🧱 拒绝一次性 Notebook**：所有正式组件沉淀在 [`src/vla_step/`](src/vla_step)，章节实验直接导入复用，最终无缝拼成可训练、可闭环评估的完整 VLA 策略。

---

## 🗺️ 学习路线与实验入口

> **当前进度**：已完成 **第 00–07 章**全部原理笔记、Colab/本地实验与核心模块（覆盖环境、动作、数据、视觉、语言、注意力融合与完整策略装配）；正在推进 **第 08–09 章**单卡 RTX 4090 训练与仿真闭环评估。

| 章节 | 主题 | 状态 | 原理笔记 | 动手实验 | 在线运行 |
| --- | --- | --- | --- | --- | --- |
| **00** | VLA 是什么与整体数据流 | ✅ 完成 | [VLA是什么](chapters/00_overview/VLA是什么.md) | — | — |
| **01** | 物理引擎、仿真环境与演示数据 | ✅ 完成 | [仿真环境与演示数据](chapters/01_environment/仿真环境与演示数据.md) | [实验说明](chapters/01_environment/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/01_environment/lab/colab.ipynb) |
| **02** | 机械臂动作空间、FK/IK 与动作块 | ✅ 完成 | [机械臂动作](chapters/02_action/机械臂动作.md) | [实验说明](chapters/02_action/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/02_action/lab/colab.ipynb) |
| **03** | HDF5 轨迹解析、样本构造与归一化 | ✅ 完成 | [数据集与样本构造](chapters/03_dataset/数据集与样本构造.md) | [实验说明](chapters/03_dataset/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/03_dataset/lab/colab.ipynb) |
| **04** | 视觉编码：图像变成 `8 × 8` 空间 Token | ✅ 完成 | [视觉编码](chapters/04_vision/视觉编码.md) | [实验说明](chapters/04_vision/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/04_vision/lab/colab.ipynb) |
| **05** | 语言编码：分词、位置编码与 Padding Mask | ✅ 完成 | [语言编码](chapters/05_language/语言编码.md) | [实验说明](chapters/05_language/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/05_language/lab/colab.ipynb) |
| **06** | Q/K/V 自注意力与三模态（73 Token）融合 | ✅ 完成 | [注意力与多模态融合](chapters/06_attention/注意力与多模态融合.md) | [实验说明](chapters/06_attention/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/06_attention/lab/colab.ipynb) |
| **07** | Action Queries、动作头与 `VLAPolicy` 总装配 | ✅ 完成 | [策略与动作头](chapters/07_policy/策略与动作头.md) | [实验说明](chapters/07_policy/experiment.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/07_policy/lab/colab.ipynb) |
| **08** | 行为克隆损失、反向传播与 4090 训练 | 🚧 开发 | [规划中](chapters/08_training/README.md) | — | — |
| **09** | 闭环仿真评估、左右指令对照与失败分析 | 🚧 开发 | [规划中](chapters/09_evaluation/README.md) | — | — |

---

## 🧩 整体数据流与代码复用

本教程所有正式模型与环境接口统一维护在 [`src/vla_step/`](src/vla_step)，目前已完成前 7 章全部核心组件（完整模型前向已打通）：

```text
相机画面 (B, 128, 128, 3) ──▶ vision.py    ──▶ 视觉 Token (B, 64, D)
任务指令 (str)            ──▶ language.py  ──▶ 语言 Token (B, L, D) + padding_mask
机械臂状态 (B, 8)         ──▶ fusion.py    ──▶ 状态 Token (B, 1, D)
                                  │
                                  ▼  attention.py + fusion.py
                     三模态注意力融合 (B, 64+L+1, D)
                                  │
                                  ▼  (第 07–09 章：Action Head & 闭环控制)
                     连续动作块预测 (B, K, 7) ──▶ environment.py
```

详细目录分工与开发约定见 [目录与文件职责](docs/project_structure.md)。

---

## 🚀 快速开始

- **方式一（最推荐，零配置）**：直接点击上表任意章节的 **Open In Colab** 徽章，硬件加速器选「无（CPU）」，点击「运行全部」即可跑通并查看可视化结果。
- **方式二（本地运行）**：
  ```bash
  git clone https://github.com/Blue0w/VLA-Step-by-Step.git
  cd VLA-Step-by-Step
  pip install -e .
  ```
  各章本地依赖安装与运行命令见对应章节的 `experiment.md`。

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。如果这个教程帮到了你，欢迎点个 ⭐ **Star** 关注后续第 07–09 章的完整训练与闭环评估更新！
