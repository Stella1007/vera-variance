"""Scope-clustered paired comparisons for the end-to-end evaluation (CIs and p-values in Section 6.3).
usage: python e2e_stats.py EVAL_CSV TASKS.pkl OUT_CSV"""
import sys, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from experiments.stats import compare

ev, base, out = sys.argv[1:4]
df = pd.read_csv(ev)
if base.endswith(".pkl"):
    import pickle
    b = pd.DataFrame([(t["task_id"], t["base"]) for t in pickle.load(open(base, "rb"))], columns=["task_id", "base"])
else:
    b = pd.read_csv(base)[["task_id", "base"]]
df = df.merge(b, on="task_id", how="left")
M = ["nfr", "fca", "vxr", "dir", "dh", "typ", "cit_hit", "cit_ver", "trace", "csr"]
rows = [compare(df, "VERA", ["Direct", "RAG-BM25", "RCA-LLM", "VA-NSF", "VERA-Template", "VERA-noRepair"], M)]
for o in ["VERA-PIPE", "VERA-noPointer", "VERA-noRules"]:
    if (df.method == o).any():
        rows.append(compare(df, "VERA", [o], M))
res = pd.concat(rows)
res.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string())
