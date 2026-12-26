"""Accounting-rule layer: additive variance decomposition and transaction-level control rules.

Expense ledgers:  V = A - B = rate variance + count (volume) variance per (account, vendor) leaf
                          rate  = (a_bar - b_bar) * n_A,    count = (n_A - n_B) * b_bar
Revenue ledgers:  V = A - B = price variance + volume variance per (product, customer) leaf
                          price = (AP - BP) * AQ,           volume = (AQ - BQ) * BP
                          volume is further split at product level into sales-quantity and sales-mix
Both decompositions close exactly (sum of components = total variance).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FAV = {"expense": -1, "revenue": 1}   # sign of (A-B) that is favourable


def direction_label(kind, v):
    if abs(v) < 1e-9:
        return "on budget"
    return "favorable" if np.sign(v) == FAV[kind] else "unfavorable"


# ------------------------------------------------------------------------------ leaves
ALLOC = "amount"     # budget allocation to (budget line x counterparty): amount | count | equal | blend


def build_leaves(scope, use_rules=True, alloc=None):
    """alloc: how a budget line is spread over counterparties -- prior-period amount mix (default),
    prior-period payment-count mix, equal split over prior-period counterparties, or a 50/50 blend
    of amount mix and equal split."""
    alloc = alloc or ALLOC
    d0, d1 = scope.dims
    cy, py, bud = scope.cy, scope.py, scope.budget
    if scope.kind == "expense":
        p = py.groupby([d0, d1]).agg(py_amt=("amount", "sum"), py_n=("amount", "size")).reset_index()
        p["pos"] = p.py_amt.clip(lower=0)
        tot = p.groupby(d0).pos.transform("sum")
        p["share"] = np.where(tot > 0, p.pos / tot.replace(0, np.nan), 0.0)
        p = p[p.share > 0].copy()
        p["share"] = _realloc(p, d0, alloc, "py_n")
        # accounts with no usable prior-period mix: allocate pro rata to current-period vendors
        c = cy[cy.amount > 0].groupby([d0, d1]).agg(c_amt=("amount", "sum"), c_n=("amount", "size")).reset_index()
        c["share"] = c.c_amt / c.groupby(d0).c_amt.transform("sum")
        nohist = set(bud[d0]) - set(p[d0])
        c = c[c[d0].isin(nohist)].rename(columns={"c_n": "py_n"})
        mix = pd.concat([p[[d0, d1, "share", "py_n"]], c[[d0, d1, "share", "py_n"]]], ignore_index=True)
        leaves = bud.merge(mix, on=d0, how="inner")
        leaves["B"] = leaves.budget * leaves.share
        leaves["nB"] = leaves.py_n
        ua = bud[~bud[d0].isin(mix[d0])].copy()
        ua[d1] = "<UNALLOCATED>"; ua["B"] = ua.budget; ua["nB"] = 0
        leaves = pd.concat([leaves[[d0, d1, "B", "nB"]], ua[[d0, d1, "B", "nB"]]], ignore_index=True)
        a = cy.groupby([d0, d1]).agg(A=("amount", "sum"), nA=("amount", "size")).reset_index()
        L = leaves.merge(a, on=[d0, d1], how="outer").fillna({"B": 0, "nB": 0, "A": 0, "nA": 0})
        L["V"] = L.A - L.B
        has = (L.nA > 0) & (L.nB > 0)
        bbar = np.where(L.nB > 0, L.B / L.nB.replace(0, np.nan), 0.0)
        abar = np.where(L.nA > 0, L.A / L.nA.replace(0, np.nan), 0.0)
        L["bbar"] = bbar
        L["c_rate"] = np.where(has, (abar - bbar) * L.nA, 0.0)
        L["c_vol"] = L.V - L.c_rate
    else:
        p = py.groupby([d0, d1]).agg(pyq=("qty", "sum"), py_n=("qty", "size")).reset_index()
        p["share"] = p.pyq / p.groupby(d0).pyq.transform("sum")
        p["share"] = _realloc(p, d0, alloc, "py_n")
        leaves = bud.merge(p, on=d0, how="left")
        leaves["BQ"] = leaves.bqty * leaves.share
        leaves["B"] = leaves.BQ * leaves.bprice
        leaves = leaves[[d0, d1, "BQ", "B", "bprice"]]
        a = cy.groupby([d0, d1]).agg(A=("amount", "sum"), AQ=("qty", "sum"), nA=("qty", "size")).reset_index()
        L = leaves.merge(a, on=[d0, d1], how="outer")
        L["bprice"] = L.groupby(d0).bprice.transform("max")
        new = L.bprice.isna()
        L[["BQ", "B", "A", "AQ", "nA"]] = L[["BQ", "B", "A", "AQ", "nA"]].fillna(0)
        L["bprice"] = np.where(new, L.A / L.AQ.replace(0, np.nan), L.bprice)
        L["bprice"] = L.bprice.fillna(0)
        L["nB"] = (L.BQ > 0).astype(int)
        L["V"] = L.A - L.B
        L["c_rate"] = np.where(new, 0.0, L.A - L.AQ * L.bprice)     # price variance
        L["c_vol"] = L.V - L.c_rate                                  # volume variance
        L["bbar"] = L.bprice
    L = L.reset_index(drop=True)
    L["leaf"] = np.arange(len(L))
    return L


def _realloc(p, d0, alloc, ncol):
    if alloc == "amount":
        return p["share"]
    if alloc == "count":
        return p[ncol] / p.groupby(d0)[ncol].transform("sum")
    eq = 1.0 / p.groupby(d0)[d0].transform("size")
    if alloc == "equal":
        return eq
    if alloc == "blend":
        return 0.5 * p["share"] + 0.5 * eq
    raise ValueError(alloc)


def aggregate(L, dim, kind="revenue"):
    g = L.groupby(dim).agg(B=("B", "sum"), A=("A", "sum"), V=("V", "sum"), c_rate=("c_rate", "sum"),
                           c_vol=("c_vol", "sum"), nA=("nA", "sum"), nB=("nB", "sum")).reset_index()
    if "AQ" in L.columns and dim == "product":
        q = L.groupby(dim).agg(AQ=("AQ", "sum"), BQ=("BQ", "sum"), BP=("bprice", "max")).reset_index()
        g = g.merge(q, on=dim)
        bud = g.BQ > 0
        aq_tot, bq_tot = g.loc[bud, "AQ"].sum(), g.loc[bud, "BQ"].sum()
        bm = np.where(bud, g.BQ / max(bq_tot, 1e-9), 0)
        g["c_mix"] = np.where(bud, (g.AQ - aq_tot * bm) * g.BP, 0.0)
        g["c_qty"] = g.c_vol - g.c_mix
    return g
