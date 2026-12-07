# Draws the M2 architecture diagram -> figures/m2_architecture.pdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 2.9))
ax.set_xlim(0, 11); ax.set_ylim(0, 2.9); ax.axis("off")

blocks = [
    ("Input", "last 30 minutes\n4 features\n(30 × 4)", "#e8f0fb", None),
    ("GRU (64 units)", "INT8 weights\nhidden states\nh_1 … h_30", "#d6e6f7", "13,440 params\n391,680 MACs"),
    ("Attention", "score e_t = w·h_t + b (INT8)\nsoftmax → α (FP32)\nc = Σ α_t h_t (FP32)", "#fde9d2", "65 params\n3,840 MACs"),
    ("Linear head", "INT8 weights\n64 → 5", "#d6e6f7", "325 params\n320 MACs"),
    ("Output", "requests/min\nminutes +1 … +5\n(FP32)", "#e8f0fb", None),
]

w, gap, y, h = 1.85, 0.35, 1.0, 1.55
for i, (title, body, color, cost) in enumerate(blocks):
    x = 0.15 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#5b7fa6", lw=1))
    ax.text(x + w/2, y + h - 0.22, title, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x + w/2, y + h/2 - 0.12, body, ha="center", va="center", fontsize=7.5)
    if cost:
        ax.text(x + w/2, y - 0.3, cost, ha="center", va="center", fontsize=7.5, color="#a0522d")
    if i < len(blocks) - 1:
        ax.annotate("", xy=(x + w + gap - 0.03, y + h/2), xytext=(x + w + 0.03, y + h/2),
                    arrowprops=dict(arrowstyle="->", color="#333"))

ax.text(5.5, 0.18, "M2 = M1 (GRU + attention) after post-training dynamic INT8 quantization · "
        "total 13,830 parameters, 395,840 MACs per prediction", ha="center", fontsize=8.5)

plt.savefig("figures/m2_architecture.pdf", bbox_inches="tight")
print("saved figures/m2_architecture.pdf")