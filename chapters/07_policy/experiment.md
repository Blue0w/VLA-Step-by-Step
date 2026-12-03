# 第 07 章实验 · `VLAPolicy` 端到端装配与动作预测

## 预期效果

本实验继续在 CPU 上运行。脚本会组装完整的 [`VLAPolicy`](../../src/vla_step/policy.py)，读取[第 03 章红杯小样本](../03_dataset/media/libero90-red-mug-left-sample.hdf5)的一帧画面与机械臂状态，分别配上左盘和右盘指令，跑通从原始图像到可执行 `(K, 7)` 动作块的完整链路：

| 实验内容 | 做什么 | 看什么 |
| --- | --- | --- |
| 模块参数量统计 | 实例化 `token_dim=16`（实验轻量化配置）和默认 `128` 维对比（或打印当前实验模型的参数明细） | 看视觉、语言、融合、Cross-Attention 汇总和动作头各占多少参数 |
| 归一化与滚动队列验证 | 用第 03 章训练轨迹统计 `mean, scale`，测试 `normalize → denormalize` 往返误差与 `ActionChunkQueue` | 验证前 6 维标准化、夹爪保留原值，且按 `execute_steps` 依次弹出单步 `(7,)` 动作 |
| 左 / 右指令端到端前向对比 | 同一帧 `obs[19]` 与 8 维 `state`，分别输入 `left` 和 `right` 指令 | 观察归一化输出与反归一化后的 `(K, 7)` 动作块随语言指令改变，且所有分量落在 `[-1, 1]` 内 |
| 动作查询交叉注意力可视化 | 取出 `readout_weights` 中 `K` 个 Action Query 对前 64 个视觉格子的权重 | 查看未来第 1 步到第 `K` 步分别关注画面的哪些 `8 × 8` 区域 |

### 怎么看两张图

- **`action_chunk_comparison.png`**：把模型预测并反归一化后的 `K × 7` 动作块画成条形/折线对比图（7 个控制分量 `dx, dy, dz, rx, ry, rz, gripper` 分别对比左盘指令与右盘指令）。因为此时权重仍是随机初始化，数值本身还不会去抓杯子，重点看两点：**同一画面换一个词输出确实不同**，以及**所有输出都被正确还原并限制在 `[-1, 1]` 合法区间内**。
- **`action_query_attention.png`**：横向并排显示 `Step 1` 到 `Step K` 共 `K` 张 `8 × 8` 视觉叠图，展示每个可学习 Action Query 在选定注意力头上对画面 64 个格子的交叉注意力分布（随机种子固定时便于复现对照，第 08 章训完模型后再来看会有明显语义聚焦）。

## 在免费 Colab 上运行

1. 打开 [第 07 章 Colab Notebook](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/07_policy/lab/colab.ipynb)，选择 **CPU** 运行时，点击「运行全部」。
2. 在「动手试一试」代码格里修改参数，再重跑参数格和结果格：

| 参数 | 试着改成 | 观察什么 |
| --- | --- | --- |
| `horizon` (`K`) | 从 `4` 改成 `6` 或 `1` | 输出动作块形状变成 `(K, 7)`，图 2 同步显示 `K` 步的交叉注意力热力图 |
| `execute_steps` | 从 `2` 改成 `1` 或 `4` | 观察 `ActionChunkQueue` 每次只缓存前 `execute_steps` 步、共需几次才能走完 |
| `t` | 改成 `60` 或 `-2` | 切换第 03 章轨迹里的不同时刻画面和状态 |
| `head` | `0`、`1`、`2`、`3` | 切换 `ActionQueryCrossAttention` 的不同注意力头，看各步动作查询对视觉格子的关注差异 |

## 在本地运行

用 Python 3.10–3.12，从仓库根目录安装依赖并运行（只需第 03 章小样本与 PyTorch CPU 版，无需 MuJoCo）：

```bash
python -m pip install -e . -r chapters/07_policy/lab/requirements.txt
python chapters/07_policy/lab/demo.py
python chapters/07_policy/lab/demo.py --horizon 6 --execute-steps 2 --head 1
```

两张图默认保存在 `outputs/chapter07/`。

## 后续章节怎么复用

[`src/vla_step/action.py`](../../src/vla_step/action.py) 提供训练与推理共用的归一化/还原与队列工具；[`src/vla_step/policy.py`](../../src/vla_step/policy.py) 导出完整策略 `VLAPolicy`：

```python
from vla_step.policy import VLAPolicy

policy = VLAPolicy(token_dim=128, horizon=4)
# 推理时一行拿到还原到 [-1, 1] 的 (B, K, 7) 动作块：
actions = policy.predict_actions(
    sample.image, sample.state, [sample.instruction], action_mean, action_scale
)
```

第 08 章会直接调用 `VLAPolicy.forward()` 与 `normalize_actions()` 计算行为克隆损失并更新权重；第 09 章闭环评估则会用 `VLAPolicy.predict_actions()` 和 `ActionChunkQueue` 驱动 [第 01 章仿真环境](../../src/vla_step/environment.py)。

[返回本章笔记](策略与动作头.md) · [下一章：模型训练](../08_training/README.md)
