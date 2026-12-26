"""Fit the cross-fitted TRACE-Residual models on un-injected historical scopes.
usage: python train_trace.py OUT.pkl"""
import sys, time, pickle
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.ledger.presets import load_pgh, pgh_scopes, load_retail, retail_scopes
from vera.baselines.trace_residual import Trace, pgh_cat_map

t0 = time.time()
ps = pgh_scopes(load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet"), years=(2022, 2023, 2024))
cm = pgh_cat_map(ps)
tp = Trace(ps, "expense", cat_map=cm)
print("PGH", len(ps), "scopes", tp.n_train, "rows", {f: {t: m.mcs for t, m in d.items()} for f, d in tp.models.items()},
      f"{time.time()-t0:.0f}s", flush=True)
rs = retail_scopes(load_retail(f"{DATA}/retail/online_retail_ii.parquet"))
tr = Trace(rs, "revenue")
print("RETAIL", len(rs), "scopes", tr.n_train, "rows", {f: {t: m.mcs for t, m in d.items()} for f, d in tr.models.items()},
      f"{time.time()-t0:.0f}s", flush=True)
pickle.dump({"PGH": tp, "RETAIL": tr}, open(sys.argv[1], "wb"))
