"""Scope-disjoint VarBench split: scopes never used in the development or test splits
(PGH: cost centres in FY2022 with FY2021 as prior year; retail: country-months of 2011 with 80-149 lines).
usage: python build_disjoint.py N_PER_DATASET OUT.pkl [seed]"""
import sys, pickle, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.ledger.presets import load_pgh, pgh_scopes, load_retail, retail_scopes, _pgh_txn_table
from vera.bench.inject import inject, materiality_base, PGH_TYPES, RETAIL_TYPES

n, out = int(sys.argv[1]), sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2
rng = np.random.default_rng(seed)
pgh = load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet")
ps = pgh_scopes(pgh, years=(2022,))
aa = pgh[pgh.ledger_type == "AA"]
g = aa[aa.fy == 2022]
pool = _pgh_txn_table(g); pool["cc"] = g.cost_center_job.str.strip().values; pool["txn_id"] = "X" + pool.txn_id
rt = load_retail(f"{DATA}/retail/online_retail_ii.parquet")
big = {s.sid for s in retail_scopes(rt)}
rs = [s for s in retail_scopes(rt, min_lines=80) if s.sid not in big]
print("scopes: PGH", len(ps), "RETAIL", len(rs), flush=True)
tasks = []
for ds, scopes, types in (("PGH", ps, PGH_TYPES), ("RETAIL", rs, RETAIL_TYPES)):
    order = rng.permutation(len(scopes)); i = j = fails = 0; bases = {}
    while i < n and j < 40 * n:
        sc = scopes[order[j % len(scopes)]]; it = types[(i + fails // (2 * len(scopes))) % len(types)]; j += 1
        op = pool[pool.cc != sc.sid.split("|")[1]] if ds == "PGH" else None
        if sc.sid not in bases:
            bases[sc.sid] = materiality_base(sc)
        r = inject(sc, it, float(rng.uniform(0.7, 1.5)), rng, other_pool=op, base=bases[sc.sid])
        if r is None:
            fails += 1; continue
        tasks.append(dict(task_id=f"{ds}-D{i:03d}", scope=r[0], gold=r[1], base=sc.sid)); i += 1
pickle.dump(tasks, open(out, "wb"))
print(len(tasks), pd.Series([t["gold"]["type"] for t in tasks]).value_counts().to_dict())
