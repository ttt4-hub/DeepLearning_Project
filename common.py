"""Shared code for all experiments: data, time split, windows, models, metrics.
Every script imports from here, so M0, M1 and M2 always see exactly the same data.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

WIN = 30          # input: last 30 minutes
HOR = 5           # output: next 5 minutes
SPLIT = (0.70, 0.15, 0.15)   # train / validation / test, by time


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_minutes(path):
    """Read per_minute.csv (made by prep_data.py)."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def split_bounds(n):
    """Index where validation and test start (time-ordered split)."""
    n_tr = int(SPLIT[0] * n)
    n_va = int(SPLIT[1] * n)
    return n_tr, n_tr + n_va


def build_features(d, n_tr):
    """4 features per minute. Log scale for traffic, sine/cosine for time of day.
    Mean and std come from the TRAINING part only (no leakage)."""
    req = d["req"].values.astype(np.float32)
    tok = (d["ctx"] + d["gen"]).values.astype(np.float32)
    mins = (d.index.hour * 60 + d.index.minute).values
    feat = np.stack([np.log1p(req), np.log1p(tok),
                     np.sin(2 * np.pi * mins / 1440),
                     np.cos(2 * np.pi * mins / 1440)], 1).astype(np.float32)
    mu, sd = feat[:n_tr].mean(0), feat[:n_tr].std(0) + 1e-6
    X = (feat - mu) / sd
    y_log = np.log1p(req)
    y_mu, y_sd = float(y_log[:n_tr].mean()), float(y_log[:n_tr].std())
    return X, req, (mu, sd, y_mu, y_sd)


def windows(X, req, lo, hi):
    """Windows whose 5 TARGET minutes are all inside [lo, hi).
    Inputs may look back before lo (past only), targets never cross a split boundary."""
    xs, ys, t0 = [], [], []
    for t in range(max(lo, WIN), hi - HOR + 1):
        xs.append(X[t - WIN:t])
        ys.append(req[t:t + HOR])
        t0.append(t)
    return (torch.tensor(np.array(xs)), torch.tensor(np.array(ys)),
            np.array(t0))


class Data:
    """Everything a script needs, built once."""
    def __init__(self, path):
        self.df = load_minutes(path)
        n = len(self.df)
        self.n_tr, self.n_te0 = split_bounds(n)
        self.X, self.req, stats = build_features(self.df, self.n_tr)
        self.mu, self.sd, self.y_mu, self.y_sd = stats
        self.Xtr, self.ytr, self.ttr = windows(self.X, self.req, 0, self.n_tr)
        self.Xva, self.yva, self.tva = windows(self.X, self.req, self.n_tr, self.n_te0)
        self.Xte, self.yte, self.tte = windows(self.X, self.req, self.n_te0, n)

    def norm(self, y):
        return (torch.log1p(y) - self.y_mu) / self.y_sd

    def denorm(self, z):
        return torch.expm1(z * self.y_sd + self.y_mu)


# ---------------- models ----------------
class GRUForecaster(nn.Module):
    """M0: GRU reads 30 minutes, the LAST hidden state goes to a linear head (5 outputs)."""
    def __init__(self, h=64):
        super().__init__()
        self.gru = nn.GRU(4, h, batch_first=True)
        self.head = nn.Linear(h, HOR)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])


class GRUAttention(nn.Module):
    """M1: score every hidden state, softmax, weighted sum, then the same linear head."""
    def __init__(self, h=64):
        super().__init__()
        self.gru = nn.GRU(4, h, batch_first=True)
        self.score = nn.Linear(h, 1)
        self.head = nn.Linear(h, HOR)

    def forward(self, x, return_weights=False):
        out, _ = self.gru(x)
        w = torch.softmax(self.score(out), dim=1)
        ctx = (w * out).sum(1)
        y = self.head(ctx)
        return (y, w.squeeze(-1)) if return_weights else y


MODELS = {"m0": GRUForecaster, "m1": GRUAttention}


# ---------------- metrics ----------------
def predict(model, X, data, bs=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            outs.append(data.denorm(model(X[i:i + bs])))
    return torch.cat(outs)


def mae(pred, y):
    return (pred - y).abs().mean().item()


def rmse(pred, y):
    return ((pred - y) ** 2).mean().sqrt().item()


def mae_per_horizon(pred, y):
    return [round(v, 1) for v in (pred - y).abs().mean(0).tolist()]


# ---------------- simple references (no learning) ----------------
def ref_repeat_last(data, t0, y):
    """Next 5 minutes = the last observed minute."""
    return torch.tensor(data.req[t0 - 1]).unsqueeze(1).repeat(1, HOR)


def ref_train_mean(data, y):
    """Always predict the average training load."""
    return torch.full_like(y, float(data.req[:data.n_tr].mean()))


def ref_same_time_yesterday(data, t0, y):
    """Next 5 minutes = the same 5 minutes one day earlier (1440 minutes back)."""
    idx = t0[:, None] + np.arange(HOR)[None, :] - 1440
    return torch.tensor(data.req[idx])