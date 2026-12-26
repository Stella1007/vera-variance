"""Scope-clustered paired comparisons for driver localisation and evidence retrieval (Sections 6.1, 6.2, 6.6).
TAVS is compared with every localisation baseline and ESR with every retrieval baseline (k = 10), per ledger.
usage: python algo_stats.py ALGO_CSV TASKS.pkl OUT_CSV"""
import os, sys, pickle
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.stats import compare

algo_p, tasks_p, out_p = sys.argv[1:4]
df = pd.read_csv(algo_p)
base = pd.DataFrame([(t["task_id"], t["base"]) for t in pickle.load(open(tasks_p, "rb"))], columns=["task_id", "base"])
df = df.merge(base, on="task_id", how="left")

LOC_BASE = ["TopContrib", "TopContrib+CT", "Adtributor", "Adtributor+CT", "TRACE", "TRACE+CT"]
EV_BASE = ["BM25", "TopAmount", "Cond-TopAmount", "Cond-BM25", "PIPE-RAG-Ledger"]
rows = []
for ds in ("PGH", "RETAIL"):
    loc = df[(df.kind == "loc") & (df.dataset == ds)]
    ev = df[(df.kind == "ev") & (df.dataset == ds) & (df.k == 10)]          # main evidence budget k = 10
    for part, ours, others, metrics in ((loc, "TAVS", LOC_BASE, ["hit@1", "hit@3", "mrr", "type_acc", "thit@1"]),
                                        (ev, "ESR", EV_BASE, ["ev_prec", "ev_hit", "ev_ver", "ev_sar"])):
        others = [o for o in others if (part.method == o).any()]
        if (part.method == ours).any() and others:
            rows.append(compare(part, ours, others, metrics).assign(dataset=ds))
res = pd.concat(rows, ignore_index=True)
res.to_csv(out_p, index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string())
