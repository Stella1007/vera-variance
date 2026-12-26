"""Localisation baselines: Adtributor (Bhagwan et al., NSDI 2014) and top-|contribution| ranking."""
from __future__ import annotations
import numpy as np


def adtributor(scope, L, T_eep=0.1, T_ep=0.67, K=5):
    d0, d1 = scope.dims
    Ftot, Atot = L.B.sum(), L.A.sum()
    V = Atot - Ftot
    res = []
    for d in (d0, d1):
        g = L.groupby(d).agg(B=("B", "sum"), A=("A", "sum"), leaves=("leaf", list)).reset_index()
        p = (g.B / max(Ftot, 1e-9)).clip(lower=1e-12); q = (g.A / max(Atot, 1e-9)).clip(lower=1e-12)
        m = (p + q) / 2
        g["S"] = 0.5 * (p * np.log(p / m) + q * np.log(q / m))
        g["EP"] = (g.A - g.B) / (V if abs(V) > 1e-9 else 1e-9)
        g = g.sort_values("S", ascending=False)
        cand, ep = [], 0.0
        for row in g.itertuples():
            if row.EP > T_eep:
                cand.append(row); ep += row.EP
                if ep > T_ep:
                    break
        res.append((sum(c.S for c in cand), d, cand))
    res.sort(key=lambda x: -x[0])
    out = []
    for _, d, cand in res:
        for c in cand:
            out.append(dict(kind="elem", values={d: getattr(c, d)}, leaves=list(c.leaves), g=float(c.A - c.B),
                            B=float(c.B), A=float(c.A), type="UNTYPED"))
    return out[:K]


def top_contribution(scope, L, K=5):
    d0, d1 = scope.dims
    rows = []
    for d in (d0, d1):
        g = L.groupby(d).agg(B=("B", "sum"), A=("A", "sum"), V=("V", "sum"), leaves=("leaf", list)).reset_index()
        for row in g.itertuples():
            rows.append(dict(kind="elem", values={d: getattr(row, d)}, leaves=list(row.leaves), g=float(row.V),
                             B=float(row.B), A=float(row.A), type="UNTYPED"))
    rows.sort(key=lambda x: -abs(x["g"]))
    return rows[:K]
