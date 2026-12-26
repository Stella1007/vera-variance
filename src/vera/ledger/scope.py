"""The `Scope`: one budget-to-actual variance question over one organisational unit and one period.

A scope holds three standardised tables:

* ``cy``  current-period postings (the actuals being explained),
* ``py``  prior-period postings (history for budget allocation, control tests and counterfactual evidence),
* ``budget``  the budget at the budget grain ``dims[0]``.

Two ledger kinds are supported, each with fixed canonical column names that every algorithm relies on:

=============  =========================  ==========================================================
kind           dims (budget grain, party)  posting columns
=============  =========================  ==========================================================
``expense``    ``("account", "vendor")``   txn_id, date, account, vendor, doc, invoice, inv_date, doctype,
                                           amount, qty, text
``revenue``    ``("product", "customer")`` txn_id, date, product, customer, doc, invoice, doctype, qty,
                                           price, amount, text
=============  =========================  ==========================================================

Expense budgets carry ``budget`` per account; revenue budgets carry ``bqty``, ``bprice`` and ``budget`` per
product. Use :func:`vera.ledger.from_frames` to build scopes from any ledger with a column mapping.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional

import pandas as pd

PLAN_GROWTH = 0.05

KINDS = ("expense", "revenue")
DIMS = {"expense": ("account", "vendor"), "revenue": ("product", "customer")}
POSTING_COLUMNS = {
    "expense": ["txn_id", "date", "account", "vendor", "doc", "invoice", "inv_date", "doctype", "amount", "qty", "text"],
    "revenue": ["txn_id", "date", "product", "customer", "doc", "invoice", "doctype", "qty", "price", "amount", "text"],
}
BUDGET_COLUMNS = {"expense": ["account", "budget"], "revenue": ["product", "bqty", "bprice", "budget"]}


@dataclasses.dataclass
class Scope:
    sid: str                    # unique id, conventionally "<dataset>|<unit>|<period>"
    dataset: str                # ledger label, e.g. "PGH", "RETAIL" or your own
    kind: str                   # "expense" or "revenue"
    name: str                   # display name of the unit (cost centre, region, ...)
    period: str                 # display label of the current period, e.g. "FY2024" or "2024-05"
    question: str               # default analyst question
    currency: str               # currency prefix used in text, e.g. "$" or "GBP "
    dims: tuple                 # (budget-grain dimension, counterparty dimension)
    cy: pd.DataFrame            # current-period postings
    py: pd.DataFrame            # prior-period postings
    budget: pd.DataFrame        # budget at the budget grain
    unit: Optional[str] = None  # organisational unit key (used by the affinity / misposting test)
    start: Optional[str] = None  # first day of the current period (YYYY-MM-DD)
    end: Optional[str] = None    # last day of the current period (YYYY-MM-DD)
    growth: float = PLAN_GROWTH  # planned growth used when a revenue budget is derived from the prior period
    subject: Optional[str] = None  # what is analysed, e.g. "Non-personnel spending" (default: Spending / Sales revenue)
    affinity: Any = dataclasses.field(default=None, repr=False, compare=False)  # optional AffinityIndex (all units)

    def copy(self) -> "Scope":
        return dataclasses.replace(self, cy=self.cy.copy(), py=self.py.copy(), budget=self.budget.copy())

    @property
    def is_expense(self) -> bool:
        return self.kind == "expense"

    def validate(self) -> "Scope":
        """Check kind, dimensions and required columns; raise ``ValueError`` with a precise message."""
        if self.kind not in KINDS:
            raise ValueError(f"Scope {self.sid}: kind must be one of {KINDS}, got {self.kind!r}")
        if tuple(self.dims) != DIMS[self.kind]:
            raise ValueError(f"Scope {self.sid}: dims must be {DIMS[self.kind]} for a {self.kind} ledger")
        for nm, df, cols in (("cy", self.cy, POSTING_COLUMNS[self.kind]), ("py", self.py, POSTING_COLUMNS[self.kind]),
                             ("budget", self.budget, BUDGET_COLUMNS[self.kind])):
            miss = [c for c in cols if c not in df.columns]
            if miss:
                raise ValueError(f"Scope {self.sid}: table {nm} lacks columns {miss}")
        if self.cy.txn_id.duplicated().any() or self.py.txn_id.duplicated().any():
            raise ValueError(f"Scope {self.sid}: txn_id must be unique within each period")
        if set(self.cy.txn_id) & set(self.py.txn_id):
            raise ValueError(f"Scope {self.sid}: txn_id values must differ between current and prior period")
        return self

    def __repr__(self) -> str:
        return (f"Scope({self.sid!r}, kind={self.kind!r}, cy={len(self.cy)} postings, py={len(self.py)} postings, "
                f"budget={len(self.budget)} lines)")
