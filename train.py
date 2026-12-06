"""Train one model with early stopping on the VALIDATION set. The test set is never touched.

Usage:
  python train.py --model m0 --seeds 42 43 44
  python train.py --model m0 --overfit_test      (sanity check only)

Outputs (per seed):
  checkpoints/{model}_seed{seed}.pt     best weights (lowest validation MAE)
  results/{model}_seed{seed}.json       curves, best epoch, validation metrics
  results/{model}_summary.json          mean and std over seeds + simple references
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from common import (Data, MODELS, set_seed, predict, mae, rmse, mae_per_horizon,
                    ref_repeat_last, ref_train_mean, ref_same_time_yesterday)

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/per_minute.csv")
p.add_argument("--model", default="m0", choices=list(MODELS))
p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
p.add_argument("--max_epochs", type=int, default=100)
p.add_argument("--patience", type=int, default=10)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--overfit_test", action="store_true")
a = p.parse_args()
os.makedirs("results", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)

D = Data(a.data)
loss_fn = nn.MSELoss()


def val_loss(model):
    model.eval()
    with torch.no_grad():
        return loss_fn(model(D.Xva), D.norm(D.yva)).item()


# ---------- sanity check: can the model memorise one small batch? ----------
if a.overfit_test:
    set_seed(a.seeds[0])
    m = MODELS[a.model](a.hidden)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    xb, yb = D.Xtr[:32], D.norm(D.ytr[:32])
    hist = []
    for step in range(300):
        opt.zero_grad(); l = loss_fn(m(xb), yb); l.backward(); opt.step()
        hist.append(l.item())
    out = {"model": a.model, "batch_size": 32, "steps": 300,
           "loss_start": round(hist[0], 4), "loss_end": float(f"{hist[-1]:.2e}"),
           "passed": hist[-1] < 1e-3}
    json.dump(out, open(f"results/{a.model}_overfit_test.json", "w"), indent=1)
    print(out); raise SystemExit


# ---------- full training, one run per seed ----------
runs = []
for seed in a.seeds:
    set_seed(seed)
    m = MODELS[a.model](a.hidden)
    opt = torch.optim.Adam(m.parameters(), a.lr)
    curve = {"train_loss": [], "val_loss": [], "val_mae": []}
    best, best_ep, bad = float("inf"), 0, 0
    t0 = time.time()
    for ep in range(1, a.max_epochs + 1):
        m.train(); perm = torch.randperm(len(D.Xtr)); tot = 0.0
        for i in range(0, len(D.Xtr), a.batch):
            idx = perm[i:i + a.batch]
            opt.zero_grad()
            l = loss_fn(m(D.Xtr[idx]), D.norm(D.ytr[idx]))
            l.backward(); opt.step()
            tot += l.item() * len(idx)
        curve["train_loss"].append(round(tot / len(D.Xtr), 5))
        curve["val_loss"].append(round(val_loss(m), 5))
        v = mae(predict(m, D.Xva, D), D.yva)
        curve["val_mae"].append(round(v, 2))
        if v < best:
            best, best_ep, bad = v, ep, 0
            torch.save(m.state_dict(), f"checkpoints/{a.model}_seed{seed}.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    train_time = time.time() - t0
    m.load_state_dict(torch.load(f"checkpoints/{a.model}_seed{seed}.pt"))
    pv = predict(m, D.Xva, D); pt = predict(m, D.Xtr, D)
    r = {"model": a.model, "seed": seed, "epochs_run": ep, "best_epoch": best_ep,
         "train_time_s": round(train_time, 1),
         "val_mae": round(mae(pv, D.yva), 2), "val_rmse": round(rmse(pv, D.yva), 2),
         "val_mae_per_horizon": mae_per_horizon(pv, D.yva),
         "train_mae": round(mae(pt, D.ytr), 2),
         "settings": vars(a) | {"seed": seed}, "curves": curve}
    json.dump(r, open(f"results/{a.model}_seed{seed}.json", "w"), indent=1)
    runs.append(r)
    print(f"seed {seed}: best epoch {best_ep}/{ep}, val MAE {r['val_mae']}, "
          f"train MAE {r['train_mae']}, {r['train_time_s']} s")

# ---------- simple references on the SAME validation windows ----------
refs = {
    "repeat_last_minute": ref_repeat_last(D, D.tva, D.yva),
    "train_mean": ref_train_mean(D, D.yva),
    "same_time_yesterday": ref_same_time_yesterday(D, D.tva, D.yva),
}
ref_out = {k: {"val_mae": round(mae(v.float(), D.yva), 2),
               "val_rmse": round(rmse(v.float(), D.yva), 2)} for k, v in refs.items()}

vm = np.array([r["val_mae"] for r in runs])
summary = {"model": a.model, "seeds": a.seeds,
           "val_mae_each_seed": vm.tolist(),
           "val_mae_mean": round(float(vm.mean()), 2),
           "val_mae_std": round(float(vm.std(ddof=1)), 2) if len(vm) > 1 else 0.0,
           "val_rmse_mean": round(float(np.mean([r["val_rmse"] for r in runs])), 2),
           "train_mae_mean": round(float(np.mean([r["train_mae"] for r in runs])), 2),
           "val_mae_per_horizon_mean": np.round(np.mean([r["val_mae_per_horizon"] for r in runs], 0), 1).tolist(),
           "best_epochs": [r["best_epoch"] for r in runs],
           "mean_val_load": round(float(D.yva.mean()), 1),
           "references_on_val": ref_out,
           "note": "Validation only. Test set not used."}
json.dump(summary, open(f"results/{a.model}_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))