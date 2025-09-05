# -*- coding: utf-8 -*-
"""
精简版：CNN + BiLSTM 的训练与推理脚本
保留你原有行为（按原始数据分割后在每段上建窗，原有 zero-filter，MaxPool(kernel=1)）。
只做去冗余与小幅稳健化（移动 device 时机、检查、统一保存路径等）。
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# ========== 配置 ==========
DATA_FILE_PATH = '../chargedata.xlsx'
MODEL_DIR = 'model'
WEIGHTS_FILE_PATH = os.path.join(MODEL_DIR, 'best_model_weights_CNN+BiLSTM.pth')
EVALUATION_RESULTS_PATH = os.path.join(MODEL_DIR, 'evaluation_results.txt')
PREDICTIONS_XLSX = os.path.join(MODEL_DIR, 'data_compare.xlsx')
LOSS_PLOT = os.path.join(MODEL_DIR, 'charge_loss_vs_epoch.png')
PREDICT_PLOT = os.path.join(MODEL_DIR, 'charge_prediction_vs_true.png')

EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 0.001
LSTM_UNITS = 128
TIME_STEPS = 20
FEATURES = 5
LSTM_LAYERS = 2
DROPOUT_RATE = 0.3
BIDIRECTIONAL = True

GRAD_CLIP = 5.0
PATIENCE = 10  # 早停

# ========== 环境初始化 ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(MODEL_DIR, exist_ok=True)
print(f"Using device: {device}")

# ========== 读取并按原始逻辑分割 ==========
df = pd.read_excel(DATA_FILE_PATH)
X = df.iloc[:, 1:1 + FEATURES].values
y = df.iloc[:, 1 + FEATURES].values

raw_train_size = int(len(X) * 0.6)
raw_val_size = int(len(X) * 0.8)

X_train_raw = X[:raw_train_size]
X_val_raw = X[raw_train_size:raw_val_size]
X_test_raw = X[raw_val_size:]

y_train_raw = y[:raw_train_size]
y_val_raw = y[raw_train_size:raw_val_size]
y_test_raw = y[raw_val_size:]


def create_dataset(data, raw_y, time_steps):
    """按你原始代码的过滤逻辑创建滑窗（在每个 data 段上分别建窗）。"""
    Xs, ys = [], []
    n = len(data)
    for i in range(n - time_steps):
        window_y = raw_y[i:i + time_steps]
        next_y = raw_y[i + time_steps]

        if next_y == 0:
            continue

        zero_indices = np.where(window_y == 0)[0]
        # 保留原始行为：允许 window_y[0]==0，但若窗口中其它位置为0则跳过
        if len(zero_indices) > 0 and np.any(zero_indices > 0):
            continue

        Xs.append(data[i:(i + time_steps)])
        ys.append(next_y)
    return np.array(Xs), np.array(ys)


# 在各分段上分别建窗（与原始脚本一致）
X_train_win, y_train_win = create_dataset(X_train_raw, y_train_raw, TIME_STEPS)
X_val_win, y_val_win = create_dataset(X_val_raw, y_val_raw, TIME_STEPS)
X_test_win, y_test_win = create_dataset(X_test_raw, y_test_raw, TIME_STEPS)

# 简单检查
if X_train_win.size == 0:
    raise RuntimeError("训练集建窗后为空，请检查数据与过滤逻辑。")

print("Window sizes (train/val/test):", len(X_train_win), len(X_val_win), len(X_test_win))

# ========== 归一化（仅对训练集 fit）==========
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_train_scaled = scaler_X.fit_transform(X_train_win.reshape(-1, FEATURES)).reshape(-1, TIME_STEPS, FEATURES)
y_train_scaled = scaler_y.fit_transform(y_train_win.reshape(-1, 1))

# val/test 使用训练时的 scaler 做 transform（若为空则处理为空数组）
def transform_or_empty(Xw, yw):
    if Xw.size == 0:
        return np.empty((0, TIME_STEPS, FEATURES)), np.empty((0, 1))
    Xs = scaler_X.transform(Xw.reshape(-1, FEATURES)).reshape(-1, TIME_STEPS, FEATURES)
    ys = scaler_y.transform(yw.reshape(-1, 1)).reshape(-1, 1)
    return Xs, ys

X_val_scaled, y_val_scaled = transform_or_empty(X_val_win, y_val_win)
X_test_scaled, y_test_scaled = transform_or_empty(X_test_win, y_test_win)

# ========== Dataset / DataLoader（保持 CPU 张量，训练/推理内部再移动 device） ==========
train_ds = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                         torch.tensor(y_train_scaled, dtype=torch.float32))
val_ds = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32),
                       torch.tensor(y_val_scaled, dtype=torch.float32))
test_ds = TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32),
                        torch.tensor(y_test_scaled, dtype=torch.float32))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# ========== 模型定义（保持你原始结构） ==========
class CNNBiLSTMModel(nn.Module):
    def __init__(self,
                 input_size,
                 hidden_size,
                 output_size,
                 conv_channels=64,
                 conv_kernel=3,
                 conv_pool=1,
                 lstm_layers=2,
                 dropout_rate=0.3,
                 bidirectional=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_size,
                      out_channels=conv_channels,
                      kernel_size=conv_kernel,
                      padding=conv_kernel // 2),
            nn.BatchNorm1d(conv_channels),   # 有助于稳定训练
            nn.ReLU(),
            # 如果 conv_pool == 1 则相当于 no-op；如果想降采样请设置为 2
            nn.MaxPool1d(kernel_size=conv_pool)
        )

        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            bidirectional=bidirectional,
            dropout=dropout_rate if lstm_layers > 1 else 0.0,
            batch_first=True
        )

        fc_in = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(fc_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, output_size)
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        # Conv & Linear 使用 xavier 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.zeros_(param.data)

    def forward(self, x):
        # x: [B, T, F]
        x = x.permute(0, 2, 1)          # -> [B, F, T]
        conv_out = self.conv(x)        # -> [B, conv_channels, T']
        lstm_in = conv_out.permute(0, 2, 1)  # -> [B, T', conv_channels]
        _, (h_n, _) = self.lstm(lstm_in)
        if self.lstm.bidirectional:
            # h_n shape: [num_layers*2, B, hidden]
            forward_last = h_n[-2]    # [B, hidden]
            backward_last = h_n[-1]   # [B, hidden]
            combined = torch.cat([forward_last, backward_last], dim=1)  # [B, hidden*2]
        else:
            combined = h_n[-1]        # [B, hidden]
        out = self.fc(combined)       # [B, output_size]
        # 保证输出为二维 [B, 1]（若 output_size == 1）
        if out.dim() == 1:
            out = out.unsqueeze(-1)
        return out



model = CNNBiLSTMModel(input_size=FEATURES, hidden_size=LSTM_UNITS, output_size=1).to(device)

# 测试维度（保持）
test_input = torch.randn(BATCH_SIZE, TIME_STEPS, FEATURES).to(device)
test_out = model(test_input)
print("模型输出维度:", test_out.shape)  # 期望 [BATCH_SIZE, 1]

# ========== 损失、优化 ==========
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ========== 训练循环（含早停与保存最佳权重） ==========
train_losses = []
val_losses = []
best_val_loss = float('inf')
no_improve_epochs = 0

for epoch in range(1, EPOCHS + 1):
    # 训练
    model.train()
    train_sum = 0.0
    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        train_sum += loss.item() * xb.size(0)
    train_epoch_loss = train_sum / len(train_loader.dataset)
    train_losses.append(train_epoch_loss)

    # 验证
    model.eval()
    val_sum = 0.0
    if len(val_ds) > 0:
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
                val_sum += criterion(out, yb).item() * xb.size(0)
        val_epoch_loss = val_sum / len(val_loader.dataset)
    else:
        val_epoch_loss = float('nan')
    val_losses.append(val_epoch_loss)

    print(f"Epoch [{epoch}/{EPOCHS}] Train Loss: {train_epoch_loss:.4f} Val Loss: {val_epoch_loss:.4f}")

    # 保存最佳模型
    if not np.isnan(val_epoch_loss) and val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        no_improve_epochs = 0
        torch.save(model.state_dict(), WEIGHTS_FILE_PATH)
    else:
        no_improve_epochs += 1
        if no_improve_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

# 训练结束，加载最佳模型（若存在）
if os.path.exists(WEIGHTS_FILE_PATH):
    state_dict = torch.load(WEIGHTS_FILE_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
else:
    print("警告：未找到最佳权重文件，使用当前模型参数进行评估。")

# ========== 保存训练曲线 ==========
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Training Loss')
if len(val_losses) > 0 and not all(np.isnan(val_losses)):
    plt.plot(val_losses, label='Validation Loss')
plt.title('Training & Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(LOSS_PLOT, dpi=300)
plt.close()
print("Loss plot saved to", LOSS_PLOT)

# ========== 在测试集上推理并评估 ==========
model.eval()
preds = []
trues = []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        out = model(xb).cpu().numpy().reshape(-1)
        preds.append(out)
        trues.append(yb.numpy().reshape(-1))
if len(preds) > 0:
    yhat_scaled = np.concatenate(preds)
    y_true_scaled = np.concatenate(trues)
    inv_yhat = scaler_y.inverse_transform(yhat_scaled.reshape(-1, 1)).reshape(-1)
    inv_y = scaler_y.inverse_transform(y_true_scaled.reshape(-1, 1)).reshape(-1)

    rmse = np.sqrt(mean_squared_error(inv_y, inv_yhat))
    mae = mean_absolute_error(inv_y, inv_yhat)

    with open(EVALUATION_RESULTS_PATH, "w", encoding='utf-8') as f:
        f.write(f"Test RMSE: {rmse:.6f}\n")
        f.write(f"Test MAE: {mae:.6f}\n")

    print(f"Test RMSE: {rmse:.6f}")
    print(f"Test MAE: {mae:.6f}")

    # 保存对比表与图
    result_df = pd.DataFrame({'True': inv_y, 'CNN+BiLSTM': inv_yhat})
    result_df.to_excel(PREDICTIONS_XLSX, index=False)
    print("Predictions saved to", PREDICTIONS_XLSX)

    plt.figure(figsize=(10, 5))
    plt.plot(inv_y, label='True', linestyle='-')
    plt.plot(inv_yhat, label='Pred', linestyle='--')
    plt.xlabel('Sample Index')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PREDICT_PLOT, dpi=300)
    plt.close()
    print("Prediction plot saved to", PREDICT_PLOT)
else:
    print("No test predictions: test set may be empty after filtering.")

print("Done.")
