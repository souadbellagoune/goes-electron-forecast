"""Train an LSTM on hourly sequences to forecast the >2 MeV electron flux.

Input: the last 72 hours of 15 hourly variables (flux, seed electrons, solar
wind, geomagnetic indices, hour of day).
Output: the change in daily mean log10 flux 1, 2 and 3 days ahead, relative to
the mean of the last 24 hours. The three horizons share one network.

Same split as train_evaluate.py:
  train 2018-2022, validation 2023 (early stopping), test 2024.
Training uses a forecast issued at every hour. The test is scored only on
forecasts issued at 23:00 UT, so the targets are exactly the daily means used
for the other models and the results can be compared directly.

Design choices, fixed before scoring on 2024:
  - inputs are standardized with training-set statistics, then clipped to
    [-5, 5]. The MLP in train_evaluate.py failed when the May 2024 storm pushed
    inputs far outside the training range; clipping limits that.
  - 5 networks with different random seeds are trained and averaged.

Usage:
    python src/train_lstm.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"

FEATURES = ["logF", "logF_E5", "logF_E7", "logF_E8", "logF_24h",
            "B_mag", "Bz_gsm", "Np", "V_sw", "P_dyn", "Kp", "Dst", "AE",
            "hour_sin", "hour_cos"]
TARGETS = ["target_h1", "target_h2", "target_h3"]
WINDOW = 72
CLIP = 5.0
SEEDS = [0, 1, 2, 3, 4]
BATCH, LR, MAX_EPOCHS, PATIENCE = 256, 1e-3, 40, 5

TRAIN_END = pd.Timestamp("2022-12-28 23:00")   # targets stay inside 2022
VAL_START, VAL_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-28 23:00")
TEST_START, TEST_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31 23:00")

torch.set_num_threads(4)


class LSTMForecaster(nn.Module):
    def __init__(self, n_in, hidden=64, layers=2, dropout=0.2, n_out=3):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])   # use the state after the last hour


def make_samples(X, Y, base, times, start, end, only_hour=None):
    """Indices t whose 72-hour window and targets are complete."""
    idx = []
    for t in range(WINDOW - 1, len(times)):
        ts = times[t]
        if ts < start or ts > end:
            continue
        if only_hour is not None and ts.hour != only_hour:
            continue
        if np.isnan(Y[t]).any() or np.isnan(base[t]):
            continue
        if np.isnan(X[t - WINDOW + 1:t + 1]).any():
            continue
        idx.append(t)
    return np.array(idx)


def windows(X, idx):
    return np.stack([X[t - WINDOW + 1:t + 1] for t in idx]).astype(np.float32)


def train_one(seed, Xtr, ytr, Xva, yva):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LSTMForecaster(Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(Xva_t), yva_t))
        history.append(val)
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, history


def main():
    t0 = time.time()
    df = pd.read_csv(PROC / "hourly.csv", index_col="time", parse_dates=True)
    times = df.index
    X_raw = df[FEATURES].to_numpy(float)
    Y = df[TARGETS].to_numpy(float)
    base = df["logF_24h"].to_numpy(float)

    i_tr = make_samples(X_raw, Y, base, times, times[0], TRAIN_END)
    i_va = make_samples(X_raw, Y, base, times, VAL_START, VAL_END)
    i_te = make_samples(X_raw, Y, base, times, TEST_START, TEST_END, only_hour=23)

    # Standardize with training statistics only, then clip.
    rows_tr = np.unique(np.concatenate([np.arange(t - WINDOW + 1, t + 1) for t in i_tr]))
    mu = np.nanmean(X_raw[rows_tr], axis=0)
    sd = np.nanstd(X_raw[rows_tr], axis=0)
    X = np.clip((X_raw - mu) / sd, -CLIP, CLIP)

    Xtr, Xva, Xte = windows(X, i_tr), windows(X, i_va), windows(X, i_te)
    ytr = (Y[i_tr] - base[i_tr, None]).astype(np.float32)
    yva = (Y[i_va] - base[i_va, None]).astype(np.float32)
    print(f"samples: train {len(i_tr)}, val {len(i_va)}, test {len(i_te)} (23:00 UT only)")

    preds, log = [], {}
    for seed in SEEDS:
        model, best, hist = train_one(seed, Xtr, ytr, Xva, yva)
        with torch.no_grad():
            preds.append(model(torch.from_numpy(Xte)).numpy())
        log[f"seed_{seed}"] = {"best_val_mse": best, "epochs": len(hist)}
        print(f"seed {seed}: best val MSE {best:.4f} after {len(hist)} epochs "
              f"({time.time() - t0:.0f} s)", flush=True)
    delta = np.mean(preds, axis=0)

    # Save predictions indexed by issue day, like train_evaluate.py does.
    issue_day = times[i_te].normalize()
    RES.mkdir(exist_ok=True)
    for k, h in enumerate((1, 2, 3)):
        out = pd.DataFrame({"obs": Y[i_te, k], "lstm": base[i_te] + delta[:, k]},
                           index=pd.DatetimeIndex(issue_day, name="time"))
        out.to_csv(RES / f"lstm_test_predictions_h{h}.csv")
    (RES / "lstm_training_log.json").write_text(json.dumps(log, indent=2))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
