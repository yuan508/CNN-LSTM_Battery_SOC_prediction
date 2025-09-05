# CNN + BiLSTM 电池 SOC 估计 — README

> 简明、工程化的项目说明。目标：提供可以直接放到 GitHub 的 README，包含项目简介、必需文件与目录、数据格式、模型架构（清晰且可复现）、训练/推理指令、常见问题与调试技巧、以及复现实验的要点。文风专业、务实，便于合作者或审稿人快速上手。

---

## 项目概述

本仓库实现了基于 **1D-CNN + 双向 LSTM (BiLSTM)** 的锂离子电池 **SOC（State of Charge）** 回归估计模型。
设计思想：用 Conv1d 提取短时局部特征，再用 BiLSTM 捕捉时序依赖，最后用全连接回归出 SOC。

主要功能：

* 数据预处理：按时间顺序分割、滑动窗口生成、基于规则过滤、MinMax 归一化
* 模型：Conv1d → (BN) → ReLU → (Pool) → BiLSTM → FC 回归头
* 训练流程：MSE 损失、Adam 优化、梯度裁剪、早停、保存最佳 state\_dict
* 推理/评估：批量预测、逆归一化、RMSE/MAE 评估、结果保存与绘图

---

## 目录结构

```
.
├
│ chargedata.xlsx            # 用户数据（不包含在仓库）
├
│ train.py                   # 训练脚本
│ test.py                    # 推理/评估脚本
├─ model/                        # 训练产物（加入 .gitignore）
│  └─ best_model_weights_CNN+BiLSTM.pth
│  └─ evaluation_results.txt
│  └─ data_compare.xlsx
│  └─ charge_prediction_vs_true.png
├─ README.md
├requirements.txt
└.gitignore
```

---

# 安装与环境

建议使用 Python 3.8+，并在虚拟环境中安装依赖。


```
numpy
pandas
scikit-learn
matplotlib
openpyxl
torch   # 请按你的 CUDA 版本从官方安装命令安装对应版本
```

安装：

```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

---

# 数据格式 & 预处理

脚本默认读取 Excel `chargedata.xlsx`，对列的假设如下（可在代码顶部修改）：

* 特征列（连续）：`df.iloc[:, 1:1+FEATURES]`，默认 `FEATURES=5`（即第 2 到第 6 列，0-based）
* 目标列（SOC）：`df.iloc[:, 1+FEATURES]`，默认第 7 列（0-based index 6）

滑动窗口：

* 窗口长度 `TIME_STEPS`（默认 20），每个样本用窗口内的特征序列预测窗口之后的第一个 SOC（next\_y）。
* 过滤规则：
  * 若 `next_y == 0` 则跳过（视为无效标签）。
  * 若窗口 `window_y` 中存在 0（除 index==0 允许情况外），则跳过该窗口。

划分方式：

* 原始序列按时间顺序切分：train = 前 60%（raw），val = 中间 20%，test = 后 20%。
* 在每个分段上分别生成滑动窗口
* 
归一化：

* 使用 `MinMaxScaler` 对 `X` 和 `y` 分别进行缩放。**仅在训练集上 fit**，对 val/test 仅做 transform。推理时必须用训练时保存的 scaler 做 inverse\_transform。

---

# 模型架构

**总体流程**：`[B, T, F] → permute → [B, F, T] → Conv1d → (BN) → ReLU → (Pool) → permute → [B, T', C] → BiLSTM → take last-layer forward/backward hidden → concat → FC -> [B, 1]`

* 输入：批次 B，时间步 T，特征数 F（默认 F=5，T=20）
* Conv1d:

  * `in_channels = F`, `out_channels = conv_channels (default 64)`, `kernel_size=3`, `padding=1`（保持长度）
  * 可选 `BatchNorm1d(conv_channels)`（脚本中通常使用）
  * 激活：`ReLU`
  * 池化：`MaxPool1d(kernel_size=1)`（no-op，若要降采样请改为 2）
* BiLSTM:

  * `input_size = conv_channels`
  * `hidden_size = LSTM_UNITS (default 128)`
  * `num_layers = LSTM_LAYERS (default 2)`
  * `bidirectional = True`
  * `dropout` 作为层间 dropout（PyTorch 在 `num_layers>1` 时生效）
* 表示聚合：

  * 取 `h_n[-2]`（最后层正向）和 `h_n[-1]`（最后层反向），拼接得到 `[B, hidden_size*2]`
* FC head:

  * `Linear(hidden*2, 64) -> ReLU -> Dropout(0.3) -> Linear(64, 1)`
  * 不在最后一层加激活（回归）

模型输出为 `[B, 1]`。

---

# 训练（quick start）

训练脚本（`train.py`）默认使用文件顶部配置参数，最关键参数：

* `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `TIME_STEPS`, `FEATURES`, `LSTM_UNITS`, `LSTM_LAYERS`, `DROPOUT_RATE`, `PATIENCE`

示例运行：

```bash
python scripts/train.py
# 或（若实现了 CLI）
python scripts/train.py --data data/chargedata.xlsx --model_dir model --epochs 200
```

训练流程要点：

* 损失函数：`MSELoss`（均方误差）
* 优化器：`Adam`
* 梯度裁剪：`nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)`（防梯度爆炸）
* 早停：基于验证集 `patience`（默认 20）
* 最佳模型保存：`torch.save(model.state_dict(), path)`（只保存 state\_dict，推荐）
* 建议保存：除了 `state_dict` 也可以同时保存 `scaler_y`（用于 inverse\_transform）

---

# 推理与评估（quick start）

推理脚本（`test.py`）加载 `state_dict` 并做批量预测。

安全加载 recommended：

```py
state_dict = torch.load(weights_path, map_location=device, weights_only=True)
model.load_state_dict(state_dict, strict=True)
```

运行示例：

```bash
python scripts/test.py --data data/chargedata.xlsx --weights model/best_model_weights_CNN+BiLSTM.pth
```

输出/保存：

* `model/evaluation_results.txt`（RMSE & MAE）
* `model/data_compare.xlsx`（True vs Pred）
* `model/charge_prediction_vs_true.png`（对比图）

---

# 复现实验与调试建议

1. **确保模型定义一致**：train.py 与 test.py 中 `CNNBiLSTMModel` 的层名称/结构必须完全一致（包括 `self.fc`/`self.linear` 名称与是否有 BatchNorm），否则 `load_state_dict(..., strict=True)` 会报错。
2. **小样本过拟合测试**（必做）：取 8–16 个样本，训练若干 epoch，看 loss 能否降到接近 0。若不能，检查损失计算/模型输出 shape（常见是 `squeeze` 导致 shape mismatch）。
3. **检查 scaler**：推理时一定要用训练时保存的 `scaler_y` 进行 `inverse_transform`。
4. **检查滑窗与 split**：确保训练和测试的窗口生成逻辑一致（你的代码在每个原始分段上分别建窗）。
5. **若使用 GPU**：确认 `map_location=device` 加载权重，且不要在 DataLoader 创建时把张量提前放到 GPU。
6. **日志**：保存训练曲线（train/val loss），记录最佳 epoch 与 val\_loss 值。

---

# 超参数建议（调参起点）

* `learning_rate`: 1e-3（默认）→ 若不稳定降到 1e-4
* `hidden_size`: 64 — 256（根据数据量）
* `batch_size`: 32 — 128（显存约束）
* `dropout`: 0.1 — 0.5
* 若改 `conv_pool` 为 2（下采样），建议同时减小 learning\_rate 并增加 hidden\_size

---


# 许可证

MIT License
---