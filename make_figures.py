"""Make the Item 2 figures from the saved result files (no training here).

Usage:  python make_figures.py --model m0
Needs:  results/{model}_seed*.json  (from train.py)
        results/{model}_cost.json   (from profile_model.py)
Makes:  figures/{model}_loss_curves.pdf
        figures/{model}_architecture.pdf
"""
import argparse, glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

p = argparse.ArgumentParser()
p.add_argument("--model", default="m0")
a = p.parse_args()
os.makedirs("figures", exist_ok=True)

# ---------- 1. loss curves: train vs validation, one colour per seed ----------
runs = [json.load(open(f)) for f in sorted(glob.glob(f"results/{a.model}_seed*.json"))]
colors = ["#4C78A8", "#F58518", "#54A24B"]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), dpi=300)
for r, c in zip(runs, colors):
    ep = range(1, len(r["curves"]["train_loss"]) + 1)
    axes[0].plot(ep, r["curves"]["train_loss"], color=c, lw=1, label=f"train, seed {r['seed']}")
    axes[0].plot(ep, r["curves"]["val_loss"], color=c, lw=1, ls="--", label=f"val, seed {r['seed']}")
    axes[1].plot(ep, r["curves"]["val_mae"], color=c, lw=1, label=f"seed {r['seed']}")
    axes[1].axvline(r["best_epoch"], color=c, lw=0.6, ls=":")
axes[0].set_ylabel("MSE (normalised log scale)", fontsize=6)
axes[1].set_ylabel("validation MAE (requests/min)", fontsize=6)
axes[0].set_title("Training vs validation loss", fontsize=7)
axes[1].set_title("Validation MAE (dotted = best epoch)", fontsize=7)
for ax in axes:
    ax.set_xlabel("epoch", fontsize=6); ax.tick_params(labelsize=5)
    ax.legend(fontsize=4.5, frameon=False)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
axes[0].set_yscale("log")
plt.tight_layout(pad=0.3); plt.savefig(f"figures/{a.model}_loss_curves.pdf"); plt.close()

# ---------- 2. architecture diagram with parameters and MACs per block ----------
cost = json.load(open(f"results/{a.model}_cost.json"))
pb, mb = cost["params_per_block"], cost["macs_per_block"]
boxes = [
    ("Input", "last 30 minutes\n4 features each\n(30 x 4)", None),
    ("GRU (64 units)", "reads minute 1 to 30\nupdate + reset gates\nmemory h_t (64)",
     f"{pb['gru']:,} params\n{mb['gru']:,} MACs"),
    ("Last state h_30", "64 numbers that\nsummarise the\n30 minutes", None),
    ("Linear head", "64 -> 5", f"{pb['head']:,} params\n{mb['head']:,} MACs"),
    ("Output", "requests/min for\nminutes +1 ... +5", None),
]
fig, ax = plt.subplots(figsize=(6.6, 1.9), dpi=300)
ax.set_xlim(0, len(boxes) * 2); ax.set_ylim(0, 2.4); ax.axis("off")
fills = ["#EAF2FB", "#DCEBF8", "#EAF2FB", "#DCEBF8", "#EAF2FB"]
for i, (title, body, cost_txt) in enumerate(boxes):
    x = i * 2 + 0.15
    ax.add_patch(FancyBboxPatch((x, 0.75), 1.7, 1.3, boxstyle="round,pad=0.03",
                                fc=fills[i], ec="#2F5D8A", lw=0.8))
    ax.text(x + 0.85, 1.85, title, ha="center", va="center", fontsize=6.5, weight="bold")
    ax.text(x + 0.85, 1.3, body, ha="center", va="center", fontsize=5)
    if cost_txt:
        ax.text(x + 0.85, 0.45, cost_txt, ha="center", va="center", fontsize=5, color="#7A3E00")
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x + 2.0, 1.4), xytext=(x + 1.75, 1.4),
                    arrowprops=dict(arrowstyle="->", lw=0.8, color="#2F5D8A"))
ax.text(len(boxes), 0.05,
        f"M0 total: {cost['params_total']:,} parameters, {cost['macs_total']:,} MACs per prediction, "
        f"{cost['size_kb']} kB", ha="center", fontsize=5.5)
plt.tight_layout(pad=0.1); plt.savefig(f"figures/{a.model}_architecture.pdf"); plt.close()
print("saved figures/%s_loss_curves.pdf and figures/%s_architecture.pdf" % (a.model, a.model))
