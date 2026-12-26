"""Ledger perturbations for robustness analysis."""
from __future__ import annotations
import numpy as np
import pandas as pd

KINDS = ["budget", "names", "metadata", "background"]


def perturb(scope, kind, level, rng):
    if level <= 0:
        return scope
    s = scope.copy()
    if kind == "budget":                      # budget misestimation
        f = 1 + rng.normal(0, level, len(s.budget))
        s.budget["budget"] = s.budget.budget * np.clip(f, 0.05, None)
        if "bqty" in s.budget:
            s.budget["bqty"] = s.budget.budget / s.budget.bprice
    elif kind == "names":                     # inconsistent master data (vendor/customer spellings)
        col = s.dims[1]
        m = rng.random(len(s.cy)) < level
        suf = rng.choice([" INC", " LLC", ".", " CO", "*"], m.sum())
        s.cy.loc[m, col] = s.cy.loc[m, col].values + suf
    elif kind == "metadata":                  # missing invoice metadata
        m = rng.random(len(s.cy)) < level
        s.cy.loc[m, "invoice"] = ""
        if "inv_date" in s.cy:
            s.cy.loc[m, "inv_date"] = ""
    elif kind == "background":                # extra unexplained postings (resampled from prior period)
        n = int(level * len(s.cy))
        if n > 0 and len(s.py):
            add = s.py.sample(n, replace=True, random_state=int(rng.integers(1e9))).copy()
            add["txn_id"] = [f"BG{i}" for i in range(n)]
            add["amount"] = add.amount * rng.lognormal(0, 0.3, n)
            if "price" in add:
                add["price"] = add.amount / add.qty
            s.cy = pd.concat([s.cy, add], ignore_index=True)
    return s
