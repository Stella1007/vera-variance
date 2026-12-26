"""Driver localisation.

TAVS (Typed Additive Variance Search, ours): greedy residual search over the 2-level
attribute lattice plus rule-induced candidate drivers, with specificity refinement and
rule-based typing of every selected driver.
Baselines: Adtributor (Bhagwan et al., NSDI 2014) and top-|contribution| ranking.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _entities(scope, drv):
    return {v for v in drv["values"].values()}


def _rule_candidates(scope, L, flags):
    d0, d1 = scope.dims
    if flags is None or len(flags) == 0:
        return []
    cy = scope.cy.set_index("txn_id")
    leaf_index = {(a, b): i for i, a, b in zip(L.leaf, L[d0], L[d1])}
    cands = []
    for (rule, ent), g in flags.groupby(["rule", "entity"]):
        rows = cy.loc[g.txn_id]
        hits = {}
        for tid, r in rows.iterrows():
            li = leaf_index.get((r[d0], r[d1]))
            if li is not None:
                hits[li] = hits.get(li, 0.0) + r.amount
        ent_dim = d1                      # control tests flag counterparties (vendor / customer)
        cands.append(dict(kind="rule", rule=rule, values={ent_dim: ent}, txns=list(g.txn_id),
                          amount=float(g.amount.sum()), hits=hits))
    return cands


def tavs(scope, L, flags=None, K=5, theta=0.5, w2=0.85, w_rule=1.0, eps=0.03, use_types=True,
         use_rules=True, refine=True, rule_cap="grain"):
    """Typed Additive Variance Search.  Candidates are (lattice element, accounting component)
    pairs plus rule-induced transaction groups; residuals are tracked per component."""
    d0, d1 = scope.dims
    # component-level search only where the decomposition is backed by physical quantities
    comps = ["c_rate", "c_vol"] if (use_types and scope.kind == "revenue") else ["V"]
    R = {c: L[c].values.astype(float).copy() for c in comps}
    scale = max(np.abs(L.V.values).sum(), 1e-9)
    groups = {d: {k: np.asarray(v) for k, v in L.groupby(d).leaf.apply(list).items()} for d in (d0, d1)}
    cands = []
    for d in (d0, d1):
        for val, idx in groups[d].items():
            for c in comps:
                cands.append(dict(kind="elem", values={d: val}, idx=idx, depth=1, comp=c))
    rule_c = _rule_candidates(scope, L, flags) if use_rules else []
    selected = []
    consumed = np.zeros(len(L), bool)
    grain = L[d0].values
    for _ in range(K):
        best, best_s, best_g = None, 0.0, 0.0
        for c in cands:
            if c.get("used"):
                continue
            g = R[c["comp"]][c["idx"]].sum()
            s = abs(g)
            if s > best_s:
                best, best_s, best_g = c, s, g
        if rule_c and rule_cap == "grain":
            gres = pd.Series(sum(R[c] for c in comps), index=L.index).groupby(grain).sum().clip(lower=0)
        for c in rule_c:
            if c.get("used"):
                continue
            if rule_cap == "grain":       # flagged amount counts only up to the budget-line overrun
                byg = {}
                for li, amt in c["hits"].items():
                    if not consumed[li]:
                        byg[grain[li]] = byg.get(grain[li], 0.0) + amt
                g = sum(min(a, gres.get(k, 0.0)) for k, a in byg.items())
            elif rule_cap == "leaf":
                g = sum(min(amt, max(sum(R[cc][li] for cc in comps), 0.0)) for li, amt in c["hits"].items() if not consumed[li])
            else:
                g = sum(amt for li, amt in c["hits"].items() if not consumed[li])
            s = g * w_rule
            if s > best_s:
                best, best_s, best_g = c, s, g
        if best is None or best_s < eps * scale:
            break
        best["used"] = True
        if best["kind"] == "rule":
            for li, amt in best["hits"].items():
                if not consumed[li]:
                    tot = sum(abs(R[c][li]) for c in comps) or 1.0
                    for c in comps:          # remove the rule-explained mass from the residuals
                        R[c][li] -= amt * (abs(R[c][li]) / tot)
            drv = dict(kind="rule", values=best["values"], txns=best["txns"], g=best_g, type=best["rule"],
                       leaves=list(best["hits"].keys()), comp="rule")
        else:
            idx, refined, rc = best["idx"], False, R[best["comp"]]
            if refine and len(idx) > 1:
                sub = rc[idx]
                j = np.argmax(sub * np.sign(best_g))
                if sub[j] * np.sign(best_g) >= theta * abs(best_g):
                    idx, refined = np.array([idx[j]]), True
            vals = {d0: L[d0].iat[idx[0]], d1: L[d1].iat[idx[0]]} if refined else dict(best["values"])
            g = rc[idx].sum()
            rc[idx] = 0.0
            consumed[idx] = True
            drv = dict(kind="elem", values=vals, leaves=list(idx), g=float(g), comp=best["comp"])
        selected.append(drv)
    return type_drivers(scope, L, flags, selected, use_types)


SPECIFICITY = ["DUPLICATE", "MISPOST", "ONE_OFF"]
TYPE_SHARE = 0.5      # a control test types the driver when its flagged postings explain >= half of it
FLAG_SHARE = 0.25     # ... and is reported as an additional control finding from a quarter onwards


def type_drivers(scope, L, flags, selected, use_types=True):
    """Characterise each driver with accounting components and a rule-based type (shared post-hoc
    typing; also applied to baseline localisers as '+ common typing')."""
    fl = flags.set_index("txn_id") if flags is not None and len(flags) else None
    cyi = scope.cy.set_index("txn_id")
    for drv in selected:
        drv.setdefault("comp", "V")
        sub = L.iloc[drv["leaves"]] if drv["leaves"] else L.iloc[[]]
        drv.update(B=float(sub.B.sum()), A=float(sub.A.sum()), c_rate=float(sub.c_rate.sum()),
                   c_vol=float(sub.c_vol.sum()))
        if drv["kind"] == "rule":
            drv["type"] = drv["type"] if use_types else "UNTYPED"
            continue
        if not use_types:
            drv["type"] = "UNTYPED"; continue
        share = {}
        if fl is not None and abs(drv["g"]) > 1e-9:
            mask = np.ones(len(cyi), bool)
            for d, v in drv["values"].items():
                mask &= (cyi[d].values == v)
            ft = fl.loc[fl.index.intersection(cyi.index[mask])]
            if len(ft):
                share = {r: min(1.0, a / abs(drv["g"])) for r, a in ft.groupby("rule").amount.sum().items() if a > 0}
                drv["flag_txns"] = list(ft.index)
        ranked = sorted(share.items(), key=lambda kv: (-round(kv[1], 2), SPECIFICITY.index(kv[0])))
        if ranked and ranked[0][1] >= TYPE_SHARE:
            drv["type"] = ranked[0][0]
        elif drv["A"] <= 1e-9 and drv["B"] > 0:
            drv["type"] = "LOST" if scope.kind == "revenue" else "UNDERSPEND"
        elif drv["B"] <= 1e-9 and drv["A"] > 0:
            drv["type"] = "NEW"
        elif drv["comp"] == "c_rate" or (drv["comp"] == "V" and abs(drv["c_rate"]) >= abs(drv["c_vol"])):
            drv["type"] = "PRICE" if scope.kind == "revenue" else "RATE"
        else:
            drv["type"] = "VOLUME"
        # multi-label control findings: further control tests that explain a material part of the driver
        drv["flags"] = [(r, sh) for r, sh in ranked if r != drv["type"] and sh >= FLAG_SHARE]
    return selected


def common_typing(scope, L, flags, drivers):
    import copy
    return type_drivers(scope, L, flags, [dict(copy.deepcopy(d), type="UNTYPED") for d in drivers])


