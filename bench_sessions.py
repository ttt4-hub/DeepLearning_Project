"""Repeated latency sessions + batch sizes + operator profile.
Run 3 times:  python bench_sessions.py --session 1   (then 2, then 3)
Then:         python bench_sessions.py --summarize
Output: results/bench_session{N}.json, results/bench_summary.json
"""
import argparse, glob, json, time, warnings
import numpy as np, torch, torch.nn as nn
from common import Data, MODELS

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--session", type=int)
p.add_argument("--summarize", action="store_true")
a = p.parse_args()
NAMES = ["M0", "M1", "M2"]
BATCHES = [1, 8, 16, 64]

if a.summarize:
    runs = [json.load(open(f)) for f in sorted(glob.glob("results/bench_session*.json"))]
    summ = {"sessions": len(runs), "engine": runs[0]["engine"], "latency_ms": {}, "throughput_per_s": {}}
    for n in NAMES:
        summ["latency_ms"][n] = {}; summ["throughput_per_s"][n] = {}
        for b in BATCHES:
            meds = [r["latency"][n][str(b)]["median_ms"] for r in runs]
            summ["latency_ms"][n][str(b)] = {"session_medians": meds,
                                             "mean_of_medians": round(float(np.mean(meds)), 3),
                                             "std_of_medians": round(float(np.std(meds, ddof=1)), 3) if len(meds) > 1 else None}
            summ["throughput_per_s"][n][str(b)] = round(b / (np.mean(meds) / 1000))
    summ["profile_session1"] = runs[0]["profile"]
    json.dump(summ, open("results/bench_summary.json", "w"), indent=1)
    for n in NAMES:
        print(n, {b: summ["latency_ms"][n][str(b)]["mean_of_medians"] for b in BATCHES}, "ms")
    for n in NAMES:
        print(n, "throughput:", summ["throughput_per_s"][n], "per s")
    print("saved results/bench_summary.json"); raise SystemExit

torch.set_num_threads(1)
D = Data("data/per_minute.csv")
def load(kind):
    m = MODELS[kind](64); m.load_state_dict(torch.load(f"checkpoints/{kind}_seed42.pt")); return m.eval()
models = {"M0": load("m0"), "M1": load("m1"),
          "M2": torch.ao.quantization.quantize_dynamic(load("m1"), {nn.GRU, nn.Linear}, dtype=torch.qint8)}

ROUNDS, RUNS, WARM = 5, 200, 100
lat = {n: {} for n in NAMES}
with torch.no_grad():
    for b in BATCHES:
        x = D.Xva[:b]
        times = {n: [] for n in NAMES}
        for n in NAMES:
            for _ in range(WARM): models[n](x)
        for r in range(ROUNDS):
            for n in NAMES:
                for _ in range(RUNS):
                    t = time.perf_counter(); models[n](x); times[n].append((time.perf_counter() - t) * 1000)
        for n in NAMES:
            q = np.percentile(times[n], [25, 50, 75])
            lat[n][str(b)] = {"median_ms": round(q[1], 3), "iqr_ms": round(q[2] - q[0], 3)}
        print(f"batch {b:2d}: " + "  ".join(f"{n} {lat[n][str(b)]['median_ms']:.3f} ms" for n in NAMES))

# operator profile at batch 1: where does the time go?
from torch.profiler import profile, ProfilerActivity
prof_out = {}
x = D.Xva[:1]
for n in ["M1", "M2"]:
    with torch.no_grad():
        for _ in range(50): models[n](x)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(200): models[n](x)
    rows = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)[:8]
    total = sum(e.self_cpu_time_total for e in prof.key_averages())
    prof_out[n] = [{"op": e.key, "share_of_time": round(e.self_cpu_time_total / total, 3)} for e in rows]
    print(f"\n{n} top operators (share of CPU time):")
    for r in prof_out[n]: print(f"  {r['share_of_time']:.3f}  {r['op']}")

json.dump({"session": a.session, "engine": torch.backends.quantized.engine, "torch": torch.__version__,
           "threads": 1, "rounds": ROUNDS, "runs_per_round": RUNS, "warmup": WARM,
           "latency": lat, "profile": prof_out},
          open(f"results/bench_session{a.session}.json", "w"), indent=1)
print(f"saved results/bench_session{a.session}.json")