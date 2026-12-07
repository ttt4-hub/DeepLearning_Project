"""Window ablation: does attention help with a longer history?
Trains M0 and M1 with 15- and 60-minute windows (same settings and seeds as the
30-minute models, whose results are read from results/m0_summary.json and m1_summary.json).
  python window_study.py
Output: results/window_study.json, figures/window_study.pdf
"""
import argparse, copy, json, time
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common
from common import MODELS, set_seed, predict, mae, mae_per_horizon

p = argparse.ArgumentParser()
p.add_argument("--windows", type=int, nargs="+", default=[15, 60])
p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
p.add_argument("--max_epochs", type=int, default=100)
a = p.parse_args()
torch.set_num_threads(1)
loss_fn = nn.MSELoss()
out = {"settings": {"seeds": a.seeds, "max_epochs": a.max_epochs, "patience": 10, "lr": 1e-3,
                    "batch": 64, "hidden": 64}, "results": {}}

for k in ["m0", "m1"]:                     # 30-minute results already exist
    s = json.load(open(f"results/{k}_summary.json"))
    out["results"][f"{k}_win30"] = {"val_mae_each_seed": s["val_mae_each_seed"],
                                    "val_mae_mean": s["val_mae_mean"], "val_mae_std": s["val_mae_std"],
                                    "per_horizon_mean": s["val_mae_per_horizon_mean"]}

for w in a.windows:
    common.WIN = w                          # windows() reads this when the data is built
    D = common.Data("data/per_minute.csv")  # same 1,508 validation targets for every w
    for k in ["m0", "m1"]:
        maes, hors = [], []
        for seed in a.seeds:
            set_seed(seed)
            m = MODELS[k](64); opt = torch.optim.Adam(m.parameters(), 1e-3)
            best, best_state, bad = float("inf"), None, 0
            t0 = time.time()
            for ep in range(1, a.max_epochs + 1):
                m.train(); perm = torch.randperm(len(D.Xtr))
                for i in range(0, len(D.Xtr), 64):
                    idx = perm[i:i + 64]
                    opt.zero_grad(); loss_fn(m(D.Xtr[idx]), D.norm(D.ytr[idx])).backward(); opt.step()
                v = mae(predict(m, D.Xva, D), D.yva)
                if v < best: best, best_state, bad, best_ep = v, copy.deepcopy(m.state_dict()), 0, ep
                else:
                    bad += 1
                    if bad >= 10: break
            m.load_state_dict(best_state)
            pv = predict(m, D.Xva, D)
            maes.append(round(mae(pv, D.yva), 2)); hors.append(mae_per_horizon(pv, D.yva))
            print(f"window {w:2d}  {k}  seed {seed}: val MAE {maes[-1]}  (best epoch {best_ep}, {time.time()-t0:.0f} s)")
        out["results"][f"{k}_win{w}"] = {"val_mae_each_seed": maes,
                                         "val_mae_mean": round(float(np.mean(maes)), 2),
                                         "val_mae_std": round(float(np.std(maes, ddof=1)), 2),
                                         "per_horizon_mean": [round(float(x), 1) for x in np.mean(hors, 0)],
                                         "train_windows": len(D.Xtr), "val_windows": len(D.Xva)}
        json.dump(out, open("results/window_study.json", "w"), indent=1)

wins = sorted({int(k.split("win")[1]) for k in out["results"]})
print("\nwindow | M0 MAE | M1 MAE | M1 - M0")
for w in wins:
    r0, r1 = out["results"][f"m0_win{w}"], out["results"][f"m1_win{w}"]
    print(f"{w:6d} | {r0['val_mae_mean']:.2f} ± {r0['val_mae_std']:.2f} | "
          f"{r1['val_mae_mean']:.2f} ± {r1['val_mae_std']:.2f} | {r1['val_mae_mean'] - r0['val_mae_mean']:+.2f}")
fig, ax = plt.subplots(figsize=(5, 3.2))
for k, lab, col in [("m0", "M0 (last state)", "#4c72b0"), ("m1", "M1 (attention)", "#dd8452")]:
    ys = [out["results"][f"{k}_win{w}"]["val_mae_mean"] for w in wins]
    es = [out["results"][f"{k}_win{w}"]["val_mae_std"] for w in wins]
    ax.errorbar(wins, ys, yerr=es, marker="o", capsize=3, label=lab, color=col)
ax.set_xticks(wins); ax.set_xlabel("input window (minutes)"); ax.set_ylabel("validation MAE (req/min)")
ax.set_title("Does attention help with a longer history?", fontsize=10)
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/window_study.pdf")
print("saved results/window_study.json and figures/window_study.pdf")