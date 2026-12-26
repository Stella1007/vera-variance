"""TRACE-Residual baseline (after Chen, Zhang & Han 2023): cross-fitted conditional-median and
dispersion models of element-level variance; elements are ranked by the robust residual |z|.

For every scope the candidate space is all single-dimension values and all (d0, d1) pairs.
Features use only budget and prior-period information (never current-period actuals); the
target is the element variance scaled by the scope budget, y = V_e / B_s (retail: also the
price and volume components).  Models are trained on un-injected scopes and cross-fitted with
five groups (cost centres / countries), so a task is always scored by a model that has never
seen its organisational unit.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb
from ..attribution.identities import build_leaves

FEATS = ["etype", "logB", "logPY", "py_n", "bshare", "pyshare", "logBs", "nleaf", "py_cv", "py_maxsh",
         "has_b", "has_py", "cat", "logbp", "logbq"]


def element_table(scope, L=None, cat_map=None):
    L = build_leaves(scope) if L is None else L
    d0, d1 = scope.dims
    Bs = max(float(L.B.sum()), 1e-9)
    py = scope.py
    PYs = max(float(py.amount.clip(lower=0).sum()), 1e-9)
    rows = []
    specs = [(0, [d0]), (1, [d1]), (2, [d0, d1])]
    for et, keys in specs:
        g = L.groupby(keys).agg(B=("B", "sum"), A=("A", "sum"), V=("V", "sum"), R=("c_rate", "sum"),
                                Q=("c_vol", "sum"), leaves=("leaf", list)).reset_index()
        if "BQ" in L:
            g = g.merge(L.groupby(keys).agg(BQ=("BQ", "sum"), BP=("bprice", "max")).reset_index(), on=keys)
        pg = py.groupby(keys).amount.agg(["sum", "size", "std", "max"]).reset_index()
        g = g.merge(pg, on=keys, how="left").fillna({"sum": 0, "size": 0, "std": 0, "max": 0})
        if et == 2:
            g = g[g[d1] != "<UNALLOCATED>"]
        for r in g.itertuples(index=False):
            rd = r._asdict()
            vals = {k: rd[k] for k in keys}
            pys = max(rd["sum"], 0.0)
            c = -1
            if cat_map is not None and d0 in vals:
                c = cat_map.get(str(vals[d0]), -1)
            rows.append(dict(
                values=vals, leaves=rd["leaves"], B=rd["B"], A=rd["A"], V=rd["V"], R=rd["R"], Q=rd["Q"],
                etype=et, logB=np.log1p(max(rd["B"], 0)), logPY=np.log1p(pys), py_n=rd["size"],
                bshare=rd["B"] / Bs, pyshare=pys / PYs, logBs=np.log1p(Bs), nleaf=np.log1p(len(L)),
                py_cv=(rd["std"] / (pys / rd["size"])) if rd["size"] > 1 and pys > 0 else 0.0,
                py_maxsh=(rd["max"] / pys) if pys > 0 else 0.0, has_b=float(rd["B"] > 0),
                has_py=float(rd["size"] > 0), cat=c,
                logbp=np.log1p(rd.get("BP", 0) or 0), logbq=np.log1p(rd.get("BQ", 0) or 0),
                yV=rd["V"] / Bs, yR=rd["R"] / Bs, yQ=rd["Q"] / Bs))
    return pd.DataFrame(rows)


def _fit(X, y, mcs, seed=0):
    m = lgb.LGBMRegressor(objective="l1", n_estimators=150, num_leaves=15, learning_rate=0.05,
                          min_child_samples=mcs, random_state=seed, verbose=-1, n_jobs=1)
    return m.fit(X, y)


class TraceModel:
    """Median and dispersion models for one target, fit on training groups only."""

    def __init__(self, df, target, groups, floor=1e-3, seed=0):
        X, y = df[FEATS].values, df[target].values
        ug = np.array(sorted(set(groups)))
        rng = np.random.default_rng(seed)
        val = set(rng.choice(ug, max(1, len(ug) // 4), replace=False))
        vm = np.array([g in val for g in groups])
        best = None
        for mcs in (10, 20, 40):                     # inner grouped validation
            m = _fit(X[~vm], y[~vm], mcs, seed)
            loss = np.abs(m.predict(X[vm]) - y[vm]).mean()
            if best is None or loss < best[0]:
                best = (loss, mcs)
        self.mcs = best[1]
        # out-of-fold residuals (2 inner group folds) for the dispersion model
        half = set(ug[rng.permutation(len(ug))[: len(ug) // 2]])
        hm = np.array([g in half for g in groups])
        oof = np.zeros(len(y))
        for a, b in ((hm, ~hm), (~hm, hm)):
            oof[b] = _fit(X[a], y[a], self.mcs, seed).predict(X[b])
        self.med = _fit(X, y, self.mcs, seed)
        self.disp = _fit(X, np.abs(y - oof), self.mcs, seed)
        self.floor = floor

    def z(self, df, target):
        X = df[FEATS].values
        scale = np.maximum(1.4826 * self.disp.predict(X), self.floor)
        return np.clip((df[target].values - self.med.predict(X)) / scale, -10, 10)


def fold_of(group, k=5):
    import hashlib
    return int(hashlib.md5(str(group).encode()).hexdigest(), 16) % k


class Trace:
    """Cross-fitted TRACE-Residual over un-injected historical scopes of one ledger."""

    def __init__(self, scopes, kind, k=5, cat_map=None):
        self.kind, self.k, self.cat_map = kind, k, cat_map
        tabs = []
        for s in scopes:
            t = element_table(s, cat_map=cat_map)
            t["group"] = s.unit
            tabs.append(t)
        D = pd.concat(tabs, ignore_index=True)
        D["fold"] = [fold_of(g, k) for g in D.group]
        self.targets = ["yV"] if kind == "expense" else ["yR", "yQ"]
        self.models = {}
        for f in range(k):
            tr = D[D.fold != f]
            self.models[f] = {t: TraceModel(tr, t, list(tr.group)) for t in self.targets}
        self.n_train = len(D)

    def rank(self, scope, L=None, K=5):
        T = element_table(scope, L, cat_map=self.cat_map)
        f = fold_of(scope.unit, self.k)
        zs = [self.models[f][t].z(T, t) for t in self.targets]
        score = np.abs(zs[0]) if len(zs) == 1 else np.sqrt((zs[0] ** 2 + zs[1] ** 2) / 2)
        T = T.assign(score=score, absV=T.V.abs())
        T = T.sort_values(["score", "absV"], ascending=False, kind="mergesort").head(K)
        return [dict(kind="elem", values=r.values, leaves=list(r.leaves), g=float(r.V), B=float(r.B),
                     A=float(r.A), type="UNTYPED", score=float(r.score), comp="V") for r in T.itertuples()]


def pgh_cat_map(scopes):
    codes = sorted({str(a) for s in scopes for a in s.budget.account})
    return {c: i for i, c in enumerate(codes)}
