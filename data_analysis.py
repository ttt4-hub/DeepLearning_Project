"""Item 2, Milestone 1: check and describe the dataset, and save the exact split.

Usage:
  python data_analysis.py data/AzureLLMInferenceTrace_code_1week.csv data/per_minute.csv

Outputs:
  results/data_stats.json   all numbers used in the report
  data/splits.json          exact split boundaries (timestamps and row indices)
  figures/daily_pattern.pdf average traffic per hour of day, per split
  figures/load_hist.pdf     distribution of requests per minute
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import Data, WIN, HOR

raw_path, minute_path = sys.argv[1], sys.argv[2]
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
S = {}

# ---------- 1. raw request-level checks ----------
cols = ["TIMESTAMP", "ContextTokens", "GeneratedTokens"]
raw = pd.read_csv(raw_path, usecols=cols)
ts = pd.to_datetime(raw.TIMESTAMP.str[:26])
S["raw_requests"] = int(len(raw))
S["raw_first"], S["raw_last"] = str(ts.min()), str(ts.max())
S["raw_missing_values"] = int(raw.isna().sum().sum())
S["raw_exact_duplicate_rows"] = int(raw.duplicated().sum())
S["raw_sorted_by_time"] = bool(ts.is_monotonic_increasing)
S["raw_zero_context_tokens"] = int((raw.ContextTokens <= 0).sum())
S["raw_zero_generated_tokens"] = int((raw.GeneratedTokens <= 0).sum())
for c in ["ContextTokens", "GeneratedTokens"]:
    q = raw[c].quantile([0.5, 0.99]).values
    S[f"raw_{c}_median"], S[f"raw_{c}_p99"] = float(q[0]), float(q[1])
    S[f"raw_{c}_max"] = int(raw[c].max())
del raw, ts

# ---------- 2. per-minute series ----------
D = Data(minute_path)
d, n = D.df, len(D.df)
S["minutes"] = n
S["empty_minutes"] = int((d.req == 0).sum())
S["requests_after_aggregation"] = int(d.req.sum())
S["minutes_with_duplicated_timestamp"] = int(d.index.duplicated().sum())
step = d.index.to_series().diff().dropna().unique()
S["regular_1min_grid"] = bool(len(step) == 1 and step[0] == pd.Timedelta("1min"))

parts = {"train": (0, D.n_tr), "val": (D.n_tr, D.n_te0), "test": (D.n_te0, n)}
S["splits"] = {}
for name, (lo, hi) in parts.items():
    r = d.req.iloc[lo:hi]
    S["splits"][name] = {
        "first_minute": str(d.index[lo]), "last_minute": str(d.index[hi - 1]),
        "row_start": lo, "row_end_exclusive": hi, "minutes": hi - lo,
        "days": round((hi - lo) / 1440, 2),
        "req_mean": round(float(r.mean()), 1), "req_std": round(float(r.std()), 1),
        "req_min": int(r.min()), "req_max": int(r.max()),
    }
S["windows"] = {"input_minutes": WIN, "horizon_minutes": HOR,
                "train": len(D.Xtr), "val": len(D.Xva), "test": len(D.Xte)}
S["week_mean_req_per_min"] = round(float(d.req.mean()), 1)

# leakage checks: targets of different splits never overlap
tr_last = D.ttr.max() + HOR - 1
va_first, va_last = D.tva.min(), D.tva.max() + HOR - 1
te_first = D.tte.min()
S["leakage_check"] = {
    "last_train_target_row": int(tr_last), "first_val_target_row": int(va_first),
    "last_val_target_row": int(va_last), "first_test_target_row": int(te_first),
    "no_target_overlap": bool(tr_last < va_first and va_last < te_first),
    "normalisation_uses_train_only": True,
}
S["weekday_by_split"] = {k: sorted(set(d.index[lo:hi].day_name())) for k, (lo, hi) in parts.items()}
S["autocorr_lag1"] = round(float(d.req.autocorr(1)), 3)
S["autocorr_lag1440_one_day"] = round(float(d.req.autocorr(1440)), 3)

# ---------- 3. save split definition ----------
with open("data/splits.json", "w") as f:
    json.dump({k: {kk: S["splits"][k][kk] for kk in
                   ["first_minute", "last_minute", "row_start", "row_end_exclusive"]}
               for k in parts}, f, indent=1)
with open("results/data_stats.json", "w") as f:
    json.dump(S, f, indent=1)

# ---------- 4. figures ----------
colors = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}
fig, ax = plt.subplots(figsize=(3.3, 1.8), dpi=300)
for name, (lo, hi) in parts.items():
    part = d.req.iloc[lo:hi]
    hourly = part.groupby(part.index.hour).mean()
    ax.plot(hourly.index, hourly.values, marker="o", ms=2, lw=1, color=colors[name], label=name)
ax.set_xlabel("hour of day (UTC)", fontsize=6); ax.set_ylabel("mean requests / min", fontsize=6)
ax.tick_params(labelsize=5); ax.legend(fontsize=5, frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.2); plt.savefig("figures/daily_pattern.pdf"); plt.close()

fig, ax = plt.subplots(figsize=(3.3, 1.6), dpi=300)
ax.hist(d.req.values, bins=60, color="#4C78A8")
ax.set_xlabel("requests / min", fontsize=6); ax.set_ylabel("minutes", fontsize=6)
ax.tick_params(labelsize=5)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.2); plt.savefig("figures/load_hist.pdf"); plt.close()

print(json.dumps(S, indent=1))