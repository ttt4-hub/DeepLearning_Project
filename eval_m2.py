"""M2 = dynamic INT8 quantization of each trained M1 checkpoint (no retraining).
Evaluates on validation only and saves results/m2_summary.json."""
import json, numpy as np, torch, torch.nn as nn
from common import Data, MODELS, predict, mae, rmse, mae_per_horizon

torch.set_num_threads(1)
D = Data("data/per_minute.csv")
out = {"model": "m2", "seeds": [], "val_mae_each_seed": [], "val_rmse_each_seed": [],
       "m1_val_mae_each_seed": [], "per_horizon_each_seed": []}

for seed in [42, 43, 44]:
    m1 = MODELS["m1"](64)
    m1.load_state_dict(torch.load(f"checkpoints/m1_seed{seed}.pt"))
    m1.eval()
    m2 = torch.ao.quantization.quantize_dynamic(m1, {nn.GRU, nn.Linear}, dtype=torch.qint8)
    p1 = predict(m1, D.Xva, D)
    p2 = predict(m2, D.Xva, D)
    out["seeds"].append(seed)
    out["m1_val_mae_each_seed"].append(round(mae(p1, D.yva), 2))
    out["val_mae_each_seed"].append(round(mae(p2, D.yva), 2))
    out["val_rmse_each_seed"].append(round(rmse(p2, D.yva), 2))
    out["per_horizon_each_seed"].append([round(float(v), 1) for v in mae_per_horizon(p2, D.yva)])
    print(f"seed {seed}: M1 MAE {out['m1_val_mae_each_seed'][-1]}  ->  M2 MAE {out['val_mae_each_seed'][-1]}")

v = np.array(out["val_mae_each_seed"])
out["val_mae_mean"] = round(float(v.mean()), 2)
out["val_mae_std"] = round(float(v.std(ddof=1)), 2)
out["val_rmse_mean"] = round(float(np.mean(out["val_rmse_each_seed"])), 2)
out["val_mae_per_horizon_mean"] = [round(float(x), 1) for x in np.mean(out["per_horizon_each_seed"], axis=0)]
out["note"] = "Validation only. Test set not used."
json.dump(out, open("results/m2_summary.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["val_mae_each_seed", "val_mae_mean", "val_mae_std", "val_mae_per_horizon_mean"]}, indent=1))