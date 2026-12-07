"""Final-paper diagnostics (validation only, no new training of M0/M1).
  python diagnostics.py
Output: results/diagnostics.json, figures/attention_weights.pdf
"""
import json, warnings
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import Data, MODELS, predict, mae, mae_per_horizon, ref_repeat_last, WIN

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
D = Data("data/per_minute.csv")
SEEDS = [42, 43, 44]
out = {}

def load(kind, seed):
    m = MODELS[kind](64)
    m.load_state_dict(torch.load(f"checkpoints/{kind}_seed{seed}.pt"))
    return m.eval()

def m2_of(m1):
    return torch.ao.quantization.quantize_dynamic(m1, {nn.GRU, nn.Linear}, dtype=torch.qint8)

# high-load threshold from TRAINING targets only
thr = float(np.percentile(D.ytr.numpy(), 90))
hi = D.yva > thr                       # high-load target minutes
hi_win = D.yva.mean(1) > thr           # windows whose mean target is high-load
out["high_load_threshold_req_per_min"] = round(thr, 1)
out["share_val_target_minutes_above_threshold"] = round(hi.float().mean().item(), 3)

# ---------- 1. attention diagnostics ----------
att = {"mean_weight_per_minute": [], "weight_on_last_5_min": [], "entropy": [],
       "uniform_entropy": round(float(np.log(WIN)), 3), "cos_c_h30": [],
       "weight_on_last_5_high_load": [], "weight_on_last_5_normal": []}
for s in SEEDS:
    m = load("m1", s)
    with torch.no_grad():
        out_seq, _ = m.gru(D.Xva)
        _, w = m(D.Xva, return_weights=True)
    c = (w.unsqueeze(-1) * out_seq).sum(1)
    h30 = out_seq[:, -1]
    att["mean_weight_per_minute"].append([round(v, 4) for v in w.mean(0).tolist()])
    last5 = w[:, -5:].sum(1)
    att["weight_on_last_5_min"].append(round(last5.mean().item(), 3))
    ent = -(w * (w + 1e-12).log()).sum(1)
    att["entropy"].append(round(ent.mean().item(), 3))
    att["cos_c_h30"].append(round(nn.functional.cosine_similarity(c, h30, dim=1).mean().item(), 3))
    att["weight_on_last_5_high_load"].append(round(last5[hi_win].mean().item(), 3))
    att["weight_on_last_5_normal"].append(round(last5[~hi_win].mean().item(), 3))
out["attention"] = att

# ---------- 2-4. per-seed horizon, paired comparison, high-load ----------
per_seed = {"m0_per_horizon": [], "m1_per_horizon": [], "m1_minus_m0_per_horizon": [],
            "share_windows_m1_better": [], "high_load_mae": {"m0": [], "m1": [], "m2": []},
            "normal_load_mae": {"m0": [], "m1": [], "m2": []}}
for s in SEEDS:
    p0 = predict(load("m0", s), D.Xva, D)
    m1 = load("m1", s)
    p1 = predict(m1, D.Xva, D)
    p2 = predict(m2_of(m1), D.Xva, D)
    h0, h1 = mae_per_horizon(p0, D.yva), mae_per_horizon(p1, D.yva)
    per_seed["m0_per_horizon"].append(h0)
    per_seed["m1_per_horizon"].append(h1)
    per_seed["m1_minus_m0_per_horizon"].append([round(b - a, 1) for a, b in zip(h0, h1)])
    e0 = (p0 - D.yva).abs().mean(1); e1 = (p1 - D.yva).abs().mean(1)
    per_seed["share_windows_m1_better"].append(round((e1 < e0).float().mean().item(), 3))
    for k, p in [("m0", p0), ("m1", p1), ("m2", p2)]:
        err = (p - D.yva).abs()
        per_seed["high_load_mae"][k].append(round(err[hi].mean().item(), 1))
        per_seed["normal_load_mae"][k].append(round(err[~hi].mean().item(), 1))
rl = ref_repeat_last(D, D.tva, D.yva)
per_seed["high_load_mae_repeat_last"] = round((rl - D.yva).abs()[hi].mean().item(), 1)
out["per_seed"] = per_seed

# ---------- 5. linear baseline (ridge, closed form) ----------
Xtr = D.Xtr.reshape(len(D.Xtr), -1).numpy(); Xva = D.Xva.reshape(len(D.Xva), -1).numpy()
Ytr = D.norm(D.ytr).numpy()
A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
W = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ Ytr)
p_lin = D.denorm(torch.tensor(np.hstack([Xva, np.ones((len(Xva), 1))]) @ W, dtype=torch.float32))
out["linear_baseline"] = {"val_mae": round(mae(p_lin, D.yva), 2),
                          "per_horizon": mae_per_horizon(p_lin, D.yva),
                          "high_load_mae": round((p_lin - D.yva).abs()[hi].mean().item(), 1),
                          "params": int(W.size)}

json.dump(out, open("results/diagnostics.json", "w"), indent=1)

# ---------- figure: average attention weight per minute ----------
fig, ax = plt.subplots(figsize=(6, 3))
for s, wm in zip(SEEDS, att["mean_weight_per_minute"]):
    ax.plot(range(1, WIN + 1), wm, marker="o", ms=3, label=f"seed {s}")
ax.axhline(1 / WIN, color="gray", ls="--", lw=1, label="uniform (1/30)")
ax.set_xlabel("input minute (30 = most recent)"); ax.set_ylabel("mean attention weight")
ax.set_title("M1 attention weights on validation", fontsize=10)
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/attention_weights.pdf")

print("high-load threshold (train p90):", out["high_load_threshold_req_per_min"], "req/min")
print("attention weight on last 5 min:", att["weight_on_last_5_min"], "(uniform would be 0.167)")
print("attention entropy:", att["entropy"], "(uniform =", att["uniform_entropy"], ")")
print("cos(c, h30):", att["cos_c_h30"])
print("last-5 weight high-load / normal:", att["weight_on_last_5_high_load"], att["weight_on_last_5_normal"])
print("M1 - M0 per horizon, per seed:", per_seed["m1_minus_m0_per_horizon"])
print("share of windows where M1 beats M0:", per_seed["share_windows_m1_better"])
print("high-load MAE  M0/M1/M2:", per_seed["high_load_mae"], " repeat-last:", per_seed["high_load_mae_repeat_last"])
print("normal-load MAE M0/M1/M2:", per_seed["normal_load_mae"])
print("linear baseline:", out["linear_baseline"])
print("saved results/diagnostics.json and figures/attention_weights.pdf")