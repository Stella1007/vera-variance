"""Un-injected real scopes for the real-case evaluation (no driver is injected; the ledger is used as recorded).
usage: python build_natural.py OUT.pkl n_per_ledger [seed]"""
import sys, pickle, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.ledger.presets import load_pgh, pgh_scopes, load_retail, retail_scopes

out, n = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 31)
tasks = []
for ds, scopes in (("PGH", pgh_scopes(load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet"))),
                   ("RETAIL", retail_scopes(load_retail(f"{DATA}/retail/online_retail_ii.parquet")))):
    idx = sorted(rng.choice(len(scopes), size=min(n, len(scopes)), replace=False))
    for j, i in enumerate(idx):
        s = scopes[i]
        tasks.append(dict(task_id=f"{ds}-N{j:02d}", scope=s, base=s.sid,
                          gold=dict(entities=set(), txns=[], deltas=[], type="NONE", delta=0.0, m=0.0, period="cy")))
    print(ds, len(scopes), "scopes;", len(idx), "selected", flush=True)
pickle.dump(tasks, open(out, "wb"))
