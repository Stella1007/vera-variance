"""Build the injected-driver benchmark (VarBench) from the two real ledgers.
usage: python build_tasks.py N_PER_DATASET OUT.pkl [m_lo m_hi] [seed]"""
import sys, pickle, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.ledger.presets import load_pgh, pgh_scopes, load_retail, retail_scopes, _pgh_txn_table
from vera.bench.inject import inject, materiality_base, PGH_TYPES, RETAIL_TYPES



def build(n, m_lo=0.7, m_hi=1.5, seed=0, fixed_m=None):
    rng = np.random.default_rng(seed)
    pgh = load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet")
    ps = pgh_scopes(pgh)
    aa = pgh[pgh.ledger_type == "AA"]
    pools = {}
    for fy in (2023, 2024):
        g = aa[aa.fy == fy]
        t = _pgh_txn_table(g); t["cc"] = g.cost_center_job.str.strip().values
        t["txn_id"] = "X" + t.txn_id
        pools[fy] = t
    rt = load_retail(f"{DATA}/retail/online_retail_ii.parquet")
    rs = retail_scopes(rt)
    print("scopes: PGH", len(ps), "RETAIL", len(rs), flush=True)
    tasks = []
    bases = {}
    for ds, scopes, types in (("PGH", ps, PGH_TYPES), ("RETAIL", rs, RETAIL_TYPES)):
        order = rng.permutation(len(scopes))
        i = j = 0; fails = 0
        while i < n and j < 40 * n:
            sc = scopes[order[j % len(scopes)]]; it = types[(i + fails // (2 * len(scopes))) % len(types)]; j += 1
            m = fixed_m if fixed_m is not None else float(rng.uniform(m_lo, m_hi))
            op = None
            if ds == "PGH":
                fy = int(sc.period[2:]); cc = sc.sid.split("|")[1]
                op = pools[fy][pools[fy].cc != cc]
            if sc.sid not in bases:
                bases[sc.sid] = materiality_base(sc)
            r = inject(sc, it, m, rng, other_pool=op, base=bases[sc.sid])
            if r is None:
                fails += 1
                continue
            s2, gold = r
            tasks.append(dict(task_id=f"{ds}-{i:04d}", scope=s2, gold=gold, base=sc.sid))
            i += 1
    return tasks


if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    lo, hi = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.7, 1.5)
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    tasks = build(n, lo, hi, seed, fixed_m=lo if lo == hi else None)
    pickle.dump(tasks, open(out, "wb"))
    print(len(tasks), pd.Series([t["gold"]["type"] for t in tasks]).value_counts().to_dict())
