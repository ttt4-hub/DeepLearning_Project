"""Measure the cost of a trained model: parameters and MACs per block, file size,
CPU latency and memory. Same settings for every model, so results are comparable.

Usage:
  python profile_model.py --model m0 --ckpt checkpoints/m0_seed42.pt
  python profile_model.py --model m1 --ckpt checkpoints/m1_seed42.pt --int8   (Item 3: M2)

Output: results/{name}_cost.json
"""
import argparse, io, json, os, platform, time, warnings
import numpy as np, torch, torch.nn as nn
from common import Data, MODELS, WIN, HOR, predict, mae

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--data", default="data/per_minute.csv")
p.add_argument("--model", default="m0", choices=list(MODELS))
p.add_argument("--ckpt", required=True)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--int8", action="store_true", help="apply dynamic INT8 quantization (M2)")
p.add_argument("--runs", type=int, default=1000)
p.add_argument("--warmup", type=int, default=100)
a = p.parse_args()
torch.set_num_threads(1)               # same, fair setting for every model
os.makedirs("results", exist_ok=True)

D = Data(a.data)
model = MODELS[a.model](a.hidden)
model.load_state_dict(torch.load(a.ckpt))
model.eval()
name = a.model + ("_int8" if a.int8 else "")
if a.int8:
    model = torch.ao.quantization.quantize_dynamic(model, {nn.GRU, nn.Linear}, dtype=torch.qint8)

# ---------- 1. parameters per block (counted from the FP32 model) ----------
fp32 = MODELS[a.model](a.hidden)
blocks = {n: sum(p.numel() for p in m.parameters()) for n, m in fp32.named_children()}
params_total = sum(blocks.values())

# ---------- 2. MACs per block (one input = 30 minutes x 4 features) ----------
# A MAC = one multiply + one add. Counted from the layer shapes:
#   GRU: 3 gates, each multiplies the input (4) and the previous memory (64)
#        -> 3 * (4*64 + 64*64) MACs per minute, times 30 minutes
#   Linear head: 64 inputs x 5 outputs
#   Attention (M1 only): score 64 per minute + weighted sum 64 per minute
h, f = a.hidden, 4
macs = {"gru": 3 * (f * h + h * h) * WIN, "head": h * HOR}
if a.model == "m1":
    macs["score"] = h * WIN
    macs["weighted_sum"] = h * WIN
macs_total = sum(macs.values())

# ---------- 3. stored size (same method for every model) ----------
buf = io.BytesIO(); torch.save(model.state_dict(), buf)
size_kb = buf.getbuffer().nbytes / 1024

# ---------- 4. CPU latency: median and IQR after warm-up ----------
def latency(batch):
    x = D.Xva[:batch]
    ts = []
    with torch.no_grad():
        for _ in range(a.warmup): model(x)
        for _ in range(a.runs):
            t = time.perf_counter(); model(x); ts.append((time.perf_counter() - t) * 1000)
    q = np.percentile(ts, [25, 50, 75])
    return {"median_ms": round(q[1], 3), "iqr_ms": round(q[2] - q[0], 3),
            "per_sample_ms": round(q[1] / batch, 4)}

lat = {"batch_1": latency(1), "batch_64": latency(64)}

# ---------- 5. memory during one prediction (batch 1) ----------
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    with torch.no_grad(): model(D.Xva[:1])
alloc = sum(max(e.self_cpu_memory_usage, 0) for e in prof.key_averages())
mem = {"weights_kb": round(size_kb, 1), "activations_allocated_kb_batch1": round(alloc / 1024, 1)}

# ---------- 6. quality on validation (to place cost next to accuracy) ----------
val_mae = mae(predict(model, D.Xva, D), D.yva)

out = {"model": name, "checkpoint": a.ckpt,
       "params_per_block": blocks, "params_total": params_total,
       "macs_per_block": macs, "macs_total": macs_total,
       "size_kb": round(size_kb, 1), "latency": lat, "memory": mem,
       "val_mae": round(val_mae, 2),
       "environment": {"cpu": platform.processor() or platform.machine(),
                       "os": platform.platform(), "torch": torch.__version__,
                       "threads": 1, "warmup_runs": a.warmup, "timed_runs": a.runs}}
json.dump(out, open(f"results/{name}_cost.json", "w"), indent=1)
print(json.dumps(out, indent=1))