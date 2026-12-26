"""Transaction-level control tests.

Built-in tests
    expense ledgers  DUPLICATE (graded duplicate payment), MISPOST (vendor-unit affinity, needs an AffinityIndex),
                     ONE_OFF (large relative to the vendor's history and to the scope budget)
    revenue ledgers  DUPLICATE (repeated invoice line), ONE_OFF (unusually large order)

Custom tests plug in with :func:`register_control`; they run after the built-in tests, and a posting keeps the
first test that flagged it.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


@dataclasses.dataclass
class ControlTest:
    name: str
    fn: Callable
    kinds: Tuple[str, ...]
    label: str


_REGISTRY: Dict[str, ControlTest] = {}
BUILTIN = ("DUPLICATE", "MISPOST", "ONE_OFF")


def register_control(name: str, fn: Callable, kinds: Iterable[str] = ("expense", "revenue"), label: Optional[str] = None):
    """Register a custom control test.

    ``fn(scope)`` returns the flagged current-period postings as a DataFrame with columns ``txn_id`` and
    ``amount`` (the entity is the posting's counterparty), or an iterable of ``(txn_id, entity, amount)``.
    ``name`` becomes a driver type: TAVS types a driver with it when the flagged postings explain at least half of
    the driver, ESR puts the flagged postings first, and ``label`` describes the type on the evidence card.
    Custom tests rank after the built-in tests when two tests explain the same share of a driver.
    """
    name = name.upper()
    if name in BUILTIN:
        raise ValueError(f"{name} is a built-in control test")
    if not callable(fn):
        raise TypeError("fn must be callable")
    tavs, card = _typing_modules()
    test = ControlTest(name, fn, tuple(kinds), label or name.replace("_", " ").lower())
    if name not in tavs.SPECIFICITY:
        tavs.SPECIFICITY.append(name)
    card.TYPE_LABEL[name] = test.label
    _REGISTRY[name] = test
    return test


def _typing_modules():
    import importlib
    return importlib.import_module("vera.attribution.tavs"), importlib.import_module("vera.evidence.card")


def unregister_control(name: str):
    name = name.upper()
    _REGISTRY.pop(name, None)
    tavs, card = _typing_modules()
    if name in tavs.SPECIFICITY and name not in BUILTIN:
        tavs.SPECIFICITY.remove(name)
    card.TYPE_LABEL.pop(name, None)


def registered_controls():
    return dict(_REGISTRY)


def _run_custom(scope):
    out = []
    party = scope.dims[1]
    cyi = scope.cy.set_index("txn_id")
    for t in _REGISTRY.values():
        if scope.kind not in t.kinds:
            continue
        res = t.fn(scope)
        if isinstance(res, pd.DataFrame):
            if not len(res):
                continue
            ent = res["entity"] if "entity" in res else cyi.loc[res.txn_id, party].values
            amt = res["amount"] if "amount" in res else cyi.loc[res.txn_id, "amount"].values
            out += [(tid, t.name, e, float(a)) for tid, e, a in zip(res.txn_id, ent, amt)]
        else:
            out += [(tid, t.name, e, float(a)) for tid, e, a in res]
    return out


# ------------------------------------------------------------------------- control rules
DUP_GRADED = True


def rule_flags(scope, affinity=None):
    """Run the control tests on the current-period postings of ``scope``.

    ``affinity`` (an :class:`~vera.ledger.affinity.AffinityIndex`) enables the misposting test for expense ledgers.
    Returns a DataFrame [txn_id, rule, entity, amount]; each posting is flagged by at most one test."""
    cy, py = scope.cy, scope.py
    affinity = affinity if affinity is not None else scope.affinity
    btot = scope.budget.budget.sum()
    out = []
    if scope.kind == "expense":
        # duplicate payment: same vendor, invoice number and amount on a different document
        c = cy[(cy.invoice.str.len() > 0) & (cy.inv_date.str.len() > 0) & (cy.amount > 0)].copy()
        c["k"] = c.vendor + "|" + c.invoice + "|" + c.amount.round(2).astype(str) + "|" + c.inv_date
        c = c.sort_values(["k", "date", "doc"])
        first_doc = c.groupby("k").doc.transform("first")
        dup = c[c.duplicated("k", keep="first") & (c.doc != first_doc)]
        out += [(t.txn_id, "DUPLICATE", t.vendor, t.amount) for t in dup.itertuples()]
        if DUP_GRADED:
            # graded test: invoice date missing -> same vendor, invoice number and amount on a different
            # document, informative invoice number (>= 4 characters with a digit), postings within 60 days
            m = cy[(cy.invoice.str.len() >= 4) & cy.invoice.str.contains(r"\d") & (cy.inv_date.str.len() == 0)
                   & (cy.amount > 0)].copy()
            if len(m):
                m["k"] = m.vendor + "|" + m.invoice + "|" + m.amount.round(2).astype(str)
                m["dt"] = pd.to_datetime(m.date, errors="coerce")
                m = m.sort_values(["k", "dt", "doc"])
                f_doc = m.groupby("k").doc.transform("first")
                f_dt = m.groupby("k").dt.transform("first")
                pd_ = m[m.duplicated("k", keep="first") & (m.doc != f_doc) & ((m.dt - f_dt).dt.days.abs() <= 60)]
                out += [(t.txn_id, "DUPLICATE", t.vendor, t.amount) for t in pd_.itertuples()]
        # vendor-cost-centre affinity: vendor new to this centre and concentrated in another centre
        if affinity is not None and scope.unit is not None:
            hist = set(py.vendor)
            for v, g in cy.groupby("vendor"):
                dist = affinity.get(scope.period, v)
                if v in hist or dist is None or g.amount.sum() <= 0:
                    continue
                own = dist.get(scope.unit, 0.0)
                others = dist.drop(scope.unit, errors="ignore")
                if len(others) and others.max() >= 0.7 * dist.sum() and own <= 0.1 * dist.sum():
                    out += [(t.txn_id, "MISPOST", v, t.amount) for t in g.itertuples()]
        # one-off: large relative to vendor history and to scope budget
        allamt = pd.concat([cy.amount, py.amount])
        q1, q3 = np.percentile(allamt, [25, 75])
        fence = q3 + 3 * (q3 - q1)
        med = pd.concat([cy, py]).groupby("vendor").amount.median()
        cnt = pd.concat([cy, py]).groupby("vendor").amount.size()
        for t in cy.itertuples():
            if t.amount < max(0.02 * btot, fence):
                continue
            if cnt.get(t.vendor, 0) >= 3 and t.amount < 5 * med.get(t.vendor, 0):
                continue
            out.append((t.txn_id, "ONE_OFF", t.vendor, t.amount))
    else:
        c = cy.copy()
        c["k"] = c.invoice + "|" + c["product"] + "|" + c.qty.astype(str) + "|" + c.price.round(3).astype(str)
        dup = c[c.duplicated("k", keep="first")]
        out += [(t.txn_id, "DUPLICATE", t.customer, t.amount) for t in dup.itertuples()]
        medq = py.groupby("product").qty.median()          # historical norms (prior period)
        medr = py.groupby("product").amount.median()
        gq, gr = py.qty.median(), py.amount.median()
        for t in cy.itertuples():
            if t.amount >= max(0.02 * btot, 10 * medr.get(t.product, gr)) and t.qty >= 10 * medq.get(t.product, gq):
                out.append((t.txn_id, "ONE_OFF", t.customer, t.amount))
    if _REGISTRY:
        out += _run_custom(scope)
    f = pd.DataFrame(out, columns=["txn_id", "rule", "entity", "amount"])
    return f.drop_duplicates("txn_id", keep="first")


