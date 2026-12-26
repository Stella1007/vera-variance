"""Harder settings: (a) two simultaneous drivers per scope, (b) un-injected real scopes.
usage: python run_hard.py OUT_PREFIX [n_per_ledger]"""
import sys, pickle, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.ledger.presets import load_pgh, pgh_scopes, load_retail, retail_scopes, _pgh_txn_table
from vera.bench.inject import inject, materiality_base, PGH_TYPES, RETAIL_TYPES
from vera.attribution.identities import build_leaves
from vera.attribution.controls import rule_flags
from vera.attribution.tavs import tavs, common_typing
from vera.baselines.localisation import adtributor, top_contribution
from vera.bench.metrics import entity_match, TYPE_EQUIV
from experiments.run_algo import affinity_index

out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
vh = affinity_index()
trace = pickle.load(open(f"{CACHE}/trace.pkl", "rb"))
rng = np.random.default_rng(21)
pgh = load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet")
ps = pgh_scopes(pgh)
aa = pgh[pgh.ledger_type == "AA"]
pools = {}
for fy in (2023, 2024):
    g = aa[aa.fy == fy]
    t = _pgh_txn_table(g); t["cc"] = g.cost_center_job.str.strip().values; t["txn_id"] = "X" + t.txn_id
    pools[fy] = t
rs = retail_scopes(load_retail(f"{DATA}/retail/online_retail_ii.parquet"))


def localisers(s):
    L = build_leaves(s)
    fl = rule_flags(s, vh)
    tc = top_contribution(s, L)
    return L, fl, {"TAVS": tavs(s, L, fl), "TopContrib+CT": common_typing(s, L, fl, tc),
                   "TRACE+CT": common_typing(s, L, fl, trace[s.dataset].rank(s, L)),
                   "Adtributor+CT": common_typing(s, L, fl, adtributor(s, L))}


rows, nat = [], []
for ds, scopes, types in (("PGH", ps, PGH_TYPES), ("RETAIL", rs, RETAIL_TYPES)):
    made, j = 0, 0
    while made < N and j < 20 * N:
        sc = scopes[rng.integers(len(scopes))]; j += 1
        t1, t2 = rng.choice(types, 2, replace=False)
        base = materiality_base(sc)
        op = None
        if ds == "PGH":
            fy = int(sc.period[2:]); op = pools[fy][pools[fy].cc != sc.sid.split("|")[1]]
        r1 = inject(sc, t1, float(rng.uniform(0.7, 1.5)), rng, other_pool=op, base=base)
        if r1 is None:
            continue
        r2 = inject(r1[0], t2, float(rng.uniform(0.7, 1.5)), rng, other_pool=op, base=base)
        if r2 is None or (r2[1]["entities"] & r1[1]["entities"]):
            continue
        s2, golds = r2[0], [r1[1], r2[1]]
        _, _, loc = localisers(s2)
        for m, drv in loc.items():
            ranks = []
            for g in golds:
                rk = next((i for i, d in enumerate(drv) if entity_match(d["values"].values(), g["entities"])), None)
                trk = next((i for i, d in enumerate(drv) if entity_match(d["values"].values(), g["entities"])
                            and d.get("type") in TYPE_EQUIV[g["type"]]), None)
                ranks.append((rk, trk))
            rows.append(dict(dataset=ds, method=m, types=f"{t1}+{t2}",
                             rec5=np.mean([r is not None for r, _ in ranks]),
                             both5=float(all(r is not None for r, _ in ranks)),
                             trec5=np.mean([t is not None for _, t in ranks]),
                             rec2=np.mean([r is not None and r < 2 for r, _ in ranks])))
        made += 1
    print(ds, "multi-driver tasks", made, flush=True)
    # natural (un-injected) scopes: how often do control-test drivers appear, and how much variance is covered
    for sc in scopes:
        L, fl, loc = localisers(sc)
        drv = loc["TAVS"]
        tot = float(np.abs(L.V).sum()) or 1.0
        nat.append(dict(dataset=ds, sid=sc.sid, n_drivers=len(drv),
                        rule_top3=float(any(d.get("type") in ("DUPLICATE", "ONE_OFF", "MISPOST") for d in drv[:3])),
                        n_flagged=len(fl), flagged_share=float(fl.amount.sum() / max(sc.cy.amount.clip(lower=0).sum(), 1e-9)),
                        covered=float(sum(abs(d["g"]) for d in drv) / tot),
                        types=",".join(d.get("type", "") for d in drv)))
pd.DataFrame(rows).to_csv(out + "_multi.csv", index=False)
pd.DataFrame(nat).to_csv(out + "_natural.csv", index=False)
r = pd.DataFrame(rows)
print(r.groupby(["dataset", "method"])[["rec2", "rec5", "both5", "trec5"]].mean().round(3))
n = pd.DataFrame(nat)
print(n.groupby("dataset")[["n_drivers", "rule_top3", "n_flagged", "flagged_share", "covered"]].mean().round(3))
