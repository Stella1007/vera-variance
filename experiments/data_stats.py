"""Dataset statistics for Table 1."""
import sys, pickle, json, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.ledger.presets import load_pgh, pgh_scopes, load_retail, retail_scopes
pgh = load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet")
rt = load_retail(f"{DATA}/retail/online_retail_ii.parquet")
raw = pd.read_parquet(f"{DATA}/pgh/pgh_gl_2021_2024.parquet")
out = {}
for name, scopes in (("PGH", pgh_scopes(pgh)), ("RETAIL", retail_scopes(rt))):
    cy = sum(len(s.cy) for s in scopes); py = sum(len(s.py) for s in scopes)
    B = np.array([s.budget.budget.sum() for s in scopes]); A = np.array([s.cy.amount.sum() for s in scopes])
    out[name] = dict(scopes=len(scopes), cy_txn=cy, py_txn=py, budget_lines=int(sum(len(s.budget) for s in scopes)),
                     vendors_or_customers=int(np.mean([s.cy[s.dims[1]].nunique() for s in scopes])),
                     accounts_or_products=int(np.mean([s.cy[s.dims[0]].nunique() for s in scopes])),
                     total_budget=float(B.sum()), total_actual=float(A.sum()),
                     median_abs_var_pct=float(np.median(np.abs(A - B) / B) * 100))
out["PGH_raw_rows_2021_2024"] = int(len(raw)); out["RETAIL_raw_rows"] = 1067371
out["RETAIL_clean_rows"] = int(len(rt)); out["PGH_gf_nonpersonnel_rows"] = int(len(pgh))
t = pickle.load(open(f"{RESULTS}/tasks_main.pkl", "rb"))
out["tasks"] = pd.Series([x["task_id"][:3] + "|" + x["gold"]["type"] for x in t]).value_counts().to_dict()
out["m_mean"] = float(np.mean([x["gold"]["m"] for x in t]))
json.dump(out, open(f"{RESULTS}/data_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
