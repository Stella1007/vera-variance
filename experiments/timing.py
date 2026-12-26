"""Run-time of the deterministic stages and of the baselines' non-LLM components per scope (test split)."""
import sys, time, pickle, json, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.attribution.identities import build_leaves
from vera.attribution.controls import rule_flags
from vera.attribution.tavs import tavs
from vera.baselines.localisation import top_contribution, adtributor
from vera.evidence.retrieval import esr, conditioned
from vera.explain.methods import prepare, build, postprocess
from vera.baselines.va_nsf import Card
from experiments.run_algo import affinity_index

vh = affinity_index()
trace = pickle.load(open(f"{CACHE}/trace.pkl", "rb"))
tasks = pickle.load(open(f"{RESULTS}/tasks_test.pkl", "rb"))
raw = {}
for l in open(f"{RESULTS}/test/e2e_qwen1.5b.jsonl"):
    r = json.loads(l)
    raw[(r["task_id"], r["method"])] = r["raw"]
out = {}
for ds in ("PGH", "RETAIL"):
    tt = [t for t in tasks if t["task_id"].startswith(ds)][:40]
    tim = {k: [] for k in ("leaves", "rules", "tavs", "esr", "pipe", "trace", "verify", "asp", "n_txn")}
    for t in tt:
        s = t["scope"]
        a = time.perf_counter(); L = build_leaves(s); b = time.perf_counter()
        fl = rule_flags(s, vh); c = time.perf_counter()
        d = tavs(s, L, fl); e = time.perf_counter(); esr(s, L, d, k=10); f = time.perf_counter()
        conditioned(s, L, d, k=10, ranker="pipe", flags=fl); g = time.perf_counter()
        trace[ds].rank(s, L); h = time.perf_counter()
        tim["leaves"].append(b - a); tim["rules"].append(c - b); tim["tavs"].append(e - c); tim["esr"].append(f - e)
        tim["pipe"].append(g - f); tim["trace"].append(h - g); tim["n_txn"].append(len(s.cy) + len(s.py))
        if (t["task_id"], "VERA") in raw:
            P = prepare(t, vh, None)
            _, meta = build("VERA", P)
            a = time.perf_counter(); postprocess("VERA", raw[(t["task_id"], "VERA")], meta, P); b = time.perf_counter()
            tim["verify"].append(b - a)
            if (t["task_id"], "VA-NSF") in raw:
                card = Card(P, meta["drivers"], meta["card_f"], meta["ev_driver"], meta["entity_display"])
                try:
                    cl = json.loads(raw[(t["task_id"], "VA-NSF")].split("\n---\n")[-1])["claims"]
                    a = time.perf_counter(); card.verify(cl); b = time.perf_counter()
                    tim["asp"].append(b - a)
                except Exception:
                    pass
    out[ds] = {k: float(np.mean(v)) * (1 if k == "n_txn" else 1000) for k, v in tim.items() if v}
    out[ds]["vera_det_ms"] = sum(out[ds][k] for k in ("leaves", "rules", "tavs", "esr", "verify") if k in out[ds])
    out[ds]["max_txn"] = int(np.max(tim["n_txn"]))
print(json.dumps(out, indent=1)); json.dump(out, open(f"{RESULTS}/test/timing_test.json", "w"), indent=1)
