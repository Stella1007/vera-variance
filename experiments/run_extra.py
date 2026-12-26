"""Sensitivity, magnitude (SNR), robustness and budget-allocation experiments (no LLM).
usage: python run_extra.py {sens|robust|snr|alloc} OUT.csv [n_per_dataset] [TASKS.pkl]"""
import sys, json, pickle, copy, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from experiments.run_algo import run, affinity_index
from vera.bench.noise import perturb, KINDS
import vera.attribution.identities as VV

mode, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
tp = sys.argv[4] if len(sys.argv) > 4 else f"{RESULTS}/tasks_main.pkl"
vh = affinity_index()
trace = pickle.load(open(f"{CACHE}/trace.pkl", "rb"))
frames = []
if mode in ("sens", "robust", "alloc"):
    tasks = pickle.load(open(tp, "rb"))
    tasks = [t for t in tasks if t["task_id"].startswith("PGH")][:N] + [t for t in tasks if t["task_id"].startswith("RETAIL")][:N]
MAIN = {"loc_only_main": True, "ks": [10], "common_typing": False}
if mode == "sens":
    grid = [("theta", v) for v in (0.3, 0.5, 0.7, 0.9)] + \
           [("w_rule", v) for v in (0.6, 1.0, 1.4)] + \
           [("eps", v) for v in (0.01, 0.03, 0.1)] + \
           [("rho", v) for v in (0.4, 0.6, 0.8, 1.0)] + [("K", v) for v in (3, 5, 7)]
    for p, v in grid:
        cfg = {**MAIN, "conditioned": False, p: v}
        if p not in ("rho", "K"):
            cfg["skip_ev"] = True
        df = run(tasks, cfg, None, vh, None)
        df = df[df.method.isin(["TAVS", "ESR", "ESR-min"])]
        df["param"], df["value"] = p, v
        frames.append(df); print(p, v, flush=True)
elif mode == "robust":
    for kind in KINDS:
        for lvl in (0.0, 0.1, 0.2, 0.4):
            if lvl == 0.0 and kind != KINDS[0]:
                continue
            rng = np.random.default_rng(7)
            pt = [dict(t, scope=perturb(t["scope"], kind, lvl, rng)) for t in tasks]
            df = run(pt, MAIN, None, vh, trace)
            df["noise"], df["level"] = (kind if lvl > 0 else "none"), lvl
            frames.append(df); print(kind, lvl, flush=True)
elif mode == "alloc":
    for a in ("amount", "count", "equal", "blend"):
        VV.ALLOC = a
        df = run(tasks, {**MAIN, "conditioned": False}, None, vh, None)
        df["alloc"] = a
        frames.append(df); print(a, flush=True)
elif mode == "snr":
    from experiments.build_tasks import build
    for m in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
        tasks = build(N, seed=11, fixed_m=m)
        df = run(tasks, MAIN, None, vh, trace)
        df["m"] = m
        frames.append(df); print("m", m, flush=True)
pd.concat(frames).to_csv(out, index=False)
