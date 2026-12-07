"""Item 3 experiments (validation only, test set untouched).
Part A  Fair latency: all models timed in the SAME session, in alternating rounds.
Part B  Quantization ablation: GRU only / linear only / both -> MAE (3 seeds) and size.
Part C  Longer overfit-one-batch test for M0 and M1 (1,000 steps).
"""
import io, json, time, warnings
import numpy as np, torch, torch.nn as nn
from common import Data, MODELS, predict, mae, rmse, set_seed

warnings.filterwarnings("ignore")          # hides the torch.ao deprecation notice
torch.set_num_threads(1)
D = Data("data/per_minute.csv")
SEEDS = [42, 43, 44]

def load(kind, seed):
    m = MODELS[kind](64)
    m.load_state_dict(torch.load(f"checkpoints/{kind}_seed{seed}.pt"))
    return m.eval()

def quant(m, layers):                      # dynamic INT8 on the chosen layer types
    return torch.ao.quantization.quantize_dynamic(m, layers, dtype=torch.qint8)

def size_kb(m):                            # same method as profile_model.py
    buf = io.BytesIO(); torch.save(m.state_dict(), buf)
    return round(buf.getbuffer().nbytes / 1024, 1)

VARIANTS = {                               # name: (base model, layers to quantize)
    "M0":                    ("m0", None),
    "M1":                    ("m1", None),
    "M2 (GRU+linear)":       ("m1", {nn.GRU, nn.Linear}),
    "M1 + INT8 GRU only":    ("m1", {nn.GRU}),
    "M1 + INT8 linear only": ("m1", {nn.Linear}),
}

def build(name, seed):
    base, layers = VARIANTS[name]
    m = load(base, seed)
    return quant(m, layers) if layers else m

# ---------------- Part A: latency, alternating rounds ----------------
print("Part A: latency (this takes a few minutes) ...")
models = {n: build(n, 42) for n in VARIANTS}
ROUNDS, RUNS, WARM = 5, 200, 100
lat = {}
for batch in [1, 64]:
    x = D.Xva[:batch]
    times = {n: [] for n in models}
    round_medians = {n: [] for n in models}
    with torch.no_grad():
        for n, m in models.items():
            for _ in range(WARM): m(x)
        for r in range(ROUNDS):
            for n, m in models.items():
                ts = []
                for _ in range(RUNS):
                    t = time.perf_counter(); m(x); ts.append((time.perf_counter() - t) * 1000)
                times[n] += ts
                round_medians[n].append(float(np.median(ts)))
    for n in models:
        q = np.percentile(times[n], [25, 50, 75])
        lat.setdefault(n, {})[f"batch_{batch}"] = {
            "median_ms": round(q[1], 3), "iqr_ms": round(q[2] - q[0], 3),
            "per_sample_ms": round(q[1] / batch, 4),
            "round_medians_ms": [round(v, 3) for v in round_medians[n]]}
for n in models:
    print(f"  {n:24s} batch1 {lat[n]['batch_1']['median_ms']:.3f} ms (IQR {lat[n]['batch_1']['iqr_ms']:.3f})"
          f"   batch64 {lat[n]['batch_64']['median_ms']:.3f} ms")
json.dump({"latency": lat, "settings": {"threads": 1, "rounds": ROUNDS, "runs_per_round": RUNS,
           "warmup": WARM, "checkpoint_seed": 42, "torch": torch.__version__}},
          open("results/item3_latency.json", "w"), indent=1)

# ---------------- Part B: quantization ablation (accuracy + size) ----------------
print("Part B: quantization ablation ...")
abl = {}
for n in VARIANTS:
    maes = [mae(predict(build(n, s), D.Xva, D), D.yva) for s in SEEDS]
    rmses = [rmse(predict(build(n, s), D.Xva, D), D.yva) for s in SEEDS]
    abl[n] = {"val_mae_each_seed": [round(v, 2) for v in maes],
              "val_mae_mean": round(float(np.mean(maes)), 2),
              "val_mae_std": round(float(np.std(maes, ddof=1)), 2),
              "val_rmse_mean": round(float(np.mean(rmses)), 2),
              "size_kb": size_kb(build(n, 42))}
    print(f"  {n:24s} MAE {abl[n]['val_mae_mean']:.2f} ± {abl[n]['val_mae_std']:.2f}   size {abl[n]['size_kb']} kB")
json.dump(abl, open("results/item3_quant_ablation.json", "w"), indent=1)

# ---------------- Part C: longer overfit-one-batch test ----------------
print("Part C: overfit test with 1,000 steps ...")
xb, yb = D.Xtr[:32], D.norm(D.ytr[:32])
over = {}
for kind in ["m0", "m1"]:
    set_seed(42); m = MODELS[kind](64)
    opt = torch.optim.Adam(m.parameters(), 1e-2); hist = []
    for step in range(1000):
        opt.zero_grad(); l = nn.functional.mse_loss(m(xb), yb); l.backward(); opt.step()
        hist.append(l.item())
    over[kind] = {"loss_start": round(hist[0], 4),
                  "loss_at_300": float(f"{hist[299]:.2e}"), "loss_at_1000": float(f"{hist[-1]:.2e}"),
                  "first_step_below_1e-3": next((i + 1 for i, v in enumerate(hist) if v < 1e-3), None)}
    print(f"  {kind}: {over[kind]}")
json.dump(over, open("results/item3_overfit_long.json", "w"), indent=1)
print("done")