# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import sys
import argparse
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ----------------------------- Configuration -----------------------------
@dataclass
class Config:
    data_file: str = '../chargedata.xlsx'
    model_dir: str = 'model'
    weights_file: str = os.path.join('model', 'best_model_weights_CNN+BiLSTM.pth')
    evaluation_results_path: str = os.path.join('model', 'evaluation_results.txt')
    predictions_excel_path: str = os.path.join('model', 'data_compare.xlsx')
    plot_png: str = os.path.join('model', 'charge_prediction_vs_true.png')
    plot_eps: str = os.path.join('model', 'charge_prediction_vs_true.eps')

    # model / data params
    epochs: int = 200
    batch_size: int = 64
    learning_rate: float = 0.001
    lstm_units: int = 128
    time_steps: int = 20
    features: int = 5
    lstm_layers: int = 2
    dropout_rate: float = 0.3
    bidirectional: bool = True

    # dataset split ratios (chronological)
    train_ratio: float = 0.6
    val_ratio: float = 0.2  # remaining is test

    random_seed: int = 42


cfg = Config()


# ----------------------------- Utilities ---------------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------- Data helpers ------------------------------

def load_excel_data(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_excel(path)
    X = df.iloc[:, 1:1 + cfg.features].values
    y = df.iloc[:, 1 + cfg.features].values
    return X, y


def create_windows(X: np.ndarray, y: np.ndarray, time_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    assert X.shape[0] == y.shape[0], "X and y must have the same length"

    Xs = []
    ys = []
    n = len(X)
    for i in range(n - time_steps):
        window_y = y[i:i + time_steps]
        next_y = y[i + time_steps]

        # 保持原有过滤逻辑：当 next_y==0 跳过；当窗口内存在除第0位外的 0 时跳过
        if next_y == 0:
            continue

        zero_indices = np.where(window_y == 0)[0]
        if len(zero_indices) > 0 and np.any(zero_indices > 0):
            continue

        Xs.append(X[i:i + time_steps])
        ys.append(next_y)

    if len(Xs) == 0:
        return np.empty((0, time_steps, X.shape[1])), np.empty((0,))

    return np.stack(Xs), np.array(ys)


def temporal_train_val_test_split(Xw: np.ndarray, yw: np.ndarray, train_ratio: float, val_ratio: float) -> Tuple:
    n = len(Xw)
    if n == 0:
        return Xw, yw, Xw, yw, Xw, yw

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train = Xw[:train_end]
    y_train = yw[:train_end]
    X_val = Xw[train_end:val_end]
    y_val = yw[train_end:val_end]
    X_test = Xw[val_end:]
    y_test = yw[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test


# ----------------------------- Model ------------------------------------
class CNNBiLSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, conv_channels: int = 64,
                 conv_kernel: int = 3, conv_pool: int = 1, lstm_layers: int = 2,
                 dropout: float = 0.3, bidirectional: bool = True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=conv_channels,
                      kernel_size=conv_kernel, padding=conv_kernel // 2),
            nn.BatchNorm1d(conv_channels),   # 训练脚本里有 BN，这里也要加
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=conv_pool)
        )

        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )

        fc_in = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(   # ⚠️ 改成 fc，保持和训练脚本一致
            nn.Linear(fc_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_size)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.zeros_(param.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        conv_out = self.conv(x)
        lstm_in = conv_out.permute(0, 2, 1)

        _, (h_n, _) = self.lstm(lstm_in)

        if self.lstm.bidirectional:
            forward_last = h_n[-2]
            backward_last = h_n[-1]
            combined = torch.cat((forward_last, backward_last), dim=1)
        else:
            combined = h_n[-1]

        out = self.fc(combined)   # ⚠️ 使用 self.fc
        if out.dim() == 1:
            out = out.unsqueeze(-1)
        return out


# ----------------------------- Model I/O --------------------------------
def load_model(weights_path: str, device: torch.device) -> CNNBiLSTMModel:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model = CNNBiLSTMModel(
        input_size=cfg.features,
        hidden_size=cfg.lstm_units,
        output_size=1,
        conv_channels=64,
        lstm_layers=cfg.lstm_layers,
        dropout=cfg.dropout_rate,
        bidirectional=cfg.bidirectional
    ).to(device)

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)  # 严格匹配
    model.eval()
    return model



def inference(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    if len(X) == 0:
        return np.array([])

    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            yhat = model(xb)
            if isinstance(yhat, torch.Tensor):
                yhat = yhat.cpu().numpy()
            preds.append(yhat.reshape(-1))

    return np.concatenate(preds, axis=0)


# ----------------------------- Plotting ---------------------------------

def try_set_simhei_font():
    try:
        simhei = [f for f in font_manager.findSystemFonts(fontpaths=None) if 'SimHei' in f or 'simsun' in f.lower()]
        if simhei:
            font_manager.fontManager.addfont(simhei[0])
            plt.rcParams['font.sans-serif'] = ['SimHei']
    except Exception:
        pass


# ----------------------------- Main -------------------------------------

def main(args: argparse.Namespace | None = None) -> None:
    set_seed(cfg.random_seed)

    ensure_dir(cfg.model_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # load data
    X, y = load_excel_data(cfg.data_file)
    Xw, yw = create_windows(X, y, cfg.time_steps)

    if len(Xw) == 0:
        print("No valid windows generated. Check your data and zero-filtering rules.")
        sys.exit(1)

    X_train, y_train, X_val, y_val, X_test, y_test = temporal_train_val_test_split(
        Xw, yw, cfg.train_ratio, cfg.val_ratio)

    print(f"Windowed dataset sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # fit scalers on training set only
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_train_scaled = scaler_X.fit_transform(X_train.reshape(-1, cfg.features)).reshape(-1, cfg.time_steps, cfg.features)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).reshape(-1, 1)

    X_val_scaled = scaler_X.transform(X_val.reshape(-1, cfg.features)).reshape(-1, cfg.time_steps, cfg.features) if len(X_val) else np.empty((0, cfg.time_steps, cfg.features))
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).reshape(-1, 1) if len(y_val) else np.empty((0, 1))
    X_test_scaled = scaler_X.transform(X_test.reshape(-1, cfg.features)).reshape(-1, cfg.time_steps, cfg.features) if len(X_test) else np.empty((0, cfg.time_steps, cfg.features))
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).reshape(-1, 1) if len(y_test) else np.empty((0, 1))

    # load model
    try:
        model = load_model(cfg.weights_file, device)
    except FileNotFoundError as e:
        print(e)
        print("Aborting inference. If you want to run training, let me know and I will create a training script.")
        sys.exit(1)

    # inference on test set (batched)
    yhat_scaled = inference(model, X_test_scaled, device=device, batch_size=cfg.batch_size)

    # inverse transform
    if yhat_scaled.size:
        inv_yhat = scaler_y.inverse_transform(yhat_scaled.reshape(-1, 1)).reshape(-1)
        inv_y = scaler_y.inverse_transform(y_test_scaled.reshape(-1, 1)).reshape(-1)
    else:
        inv_yhat = np.array([])
        inv_y = np.array([])

    # metrics
    if inv_y.size and inv_yhat.size:
        rmse = float(np.sqrt(mean_squared_error(inv_y, inv_yhat)))
        mae = float(mean_absolute_error(inv_y, inv_yhat))
    else:
        rmse = float('nan')
        mae = float('nan')

    # write evaluation results
    with open(cfg.evaluation_results_path, 'w', encoding='utf-8') as f:
        f.write(f"Test RMSE: {rmse:.6f}\n")
        f.write(f"Test MAE: {mae:.6f}\n")

    print(f"Test RMSE: {rmse:.6f}")
    print(f"Test MAE: {mae:.6f}")
    print(f"Results written to {cfg.evaluation_results_path}")

    # save predictions and ground truth
    result_df = pd.DataFrame({'True': inv_y, 'CNN+BiLSTM': inv_yhat})
    result_df.to_excel(cfg.predictions_excel_path, index=False)
    print(f"Predictions saved to {cfg.predictions_excel_path}")

    # plotting (a reasonable slice if the sequence is long)
    try_set_simhei_font()
    if inv_y.size:
        plt.figure(figsize=(9, 6))
        n = len(inv_y)
        start_index = int(n * 0.35)
        end_index = int(n * 0.7)
        start_index = max(0, start_index)
        end_index = min(n, end_index)

        plt.plot(inv_y[start_index:end_index], label='实验真值', linestyle='-')
        plt.plot(inv_yhat[start_index:end_index], label='估计值', linestyle='--')
        plt.xlabel('采样点')
        plt.ylabel('SOC')
        plt.legend(loc='upper right')
        plt.ylim(0, 1.2)
        plt.tight_layout()

        # save figures
        plt.savefig(cfg.plot_png, dpi=300, transparent=False)
        plt.savefig(cfg.plot_eps, format='eps', dpi=300, transparent=False)
        print(f"Plots saved to {cfg.plot_png} and {cfg.plot_eps}")
        plt.show()
    else:
        print("No predictions to plot.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CNN + BiLSTM SOC inference script')
    parser.add_argument('--data', type=str, default=cfg.data_file)
    parser.add_argument('--weights', type=str, default=cfg.weights_file)
    args = parser.parse_args()

    # allow overriding config via CLI
    cfg.data_file = args.data
    cfg.weights_file = args.weights

    main(args)
