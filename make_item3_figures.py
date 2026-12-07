"""Item 3 figures from the saved result files.
  python make_item3_figures.py
Output: figures/item3_tradeoff.pdf, figures/item3_ablation.pdf"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

lat = json.load(open("results/item3_latency.json"))["latency"]
abl = json.load(open("results/item3_quant_ablation.json"))
ph = {m: json.load(open(f"results/{m}_summary.json"))["val_mae_per_horizon_mean"] for m in ["m0", "m1", "m2"]}
COL = {"M0": "#4c72b0", "M1": "#dd8452", "M2 (GRU+linear)": "#55a868",
       "M1 + INT8 GRU only": "#8c8c8c", "M1 + INT8 linear only": "#b0b0b0"}

# ---------- Figure 1: accuracy vs latency + per-horizon error ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
for n in ["M0", "M1", "M2 (GRU+linear)"]:
    x, xe = lat[n]["batch_1"]["median_ms"], lat[n]["batch_1"]["iqr_ms"] / 2
    y, ye = abl[n]["val_mae_mean"], abl[n]["val_mae_std"]
    a.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", ms=6 + abl[n]["size_kb"] / 6, color=COL[n], capsize=3)
    a.annotate(f"{n.split(' ')[0]}  ({abl[n]['size_kb']} kB)", (x, y), textcoords="offset points", xytext=(8, 6), fontsize=8)
a.set_xlabel("CPU latency, batch 1 (median ms, bar = IQR)")
a.set_ylabel("validation MAE (req/min, mean ± std)")
a.set_title("Accuracy vs latency (lower-left is better)", fontsize=10)
a.margins(x=0.25, y=0.3)
for m, lab in [("m0", "M0"), ("m1", "M1"), ("m2", "M2 (GRU+linear)")]:
    b.plot(range(1, 6), ph[m], marker="o", color=COL[lab], label=lab.split(" ")[0])
b.set_xticks(range(1, 6)); b.set_xlabel("forecast minute ahead")
b.set_ylabel("validation MAE (req/min)"); b.set_title("Error per horizon (mean of 3 seeds)", fontsize=10)
b.legend(fontsize=8)
for ax in (a, b): ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/item3_tradeoff.pdf")

# ---------- Figure 2: ablation (attention on/off, what to quantize) ----------
names = ["M0", "M1", "M1 + INT8 linear only", "M1 + INT8 GRU only", "M2 (GRU+linear)"]
short = ["M0\n(no attn)", "M1\n(attn)", "INT8\nlinear only", "INT8\nGRU only", "M2\nGRU+linear"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
axs[0].bar(short, [abl[n]["val_mae_mean"] for n in names], yerr=[abl[n]["val_mae_std"] for n in names],
           color=[COL[n] for n in names], capsize=3)
axs[0].set_ylim(150, 158); axs[0].set_title("Accuracy (mean ± std, 3 seeds)", fontsize=10)
axs[0].set_ylabel("validation MAE (req/min)")
axs[1].bar(short, [abl[n]["size_kb"] for n in names], color=[COL[n] for n in names])
axs[1].set_title("Stored size (kB)", fontsize=10)
axs[2].bar(short, [lat[n]["batch_1"]["median_ms"] for n in names],
           yerr=[lat[n]["batch_1"]["iqr_ms"] / 2 for n in names], color=[COL[n] for n in names], capsize=3)
axs[2].set_title("CPU latency, batch 1 (ms)", fontsize=10)
for ax in axs:
    ax.tick_params(axis="x", labelsize=7.5); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/item3_ablation.pdf")
print("saved figures/item3_tradeoff.pdf and figures/item3_ablation.pdf")