"""Load any expense or revenue ledger into :class:`~vera.ledger.scope.Scope` objects.

A :class:`LedgerSchema` maps the columns of your posting table onto VERA's canonical fields; a
:class:`BudgetSchema` does the same for the budget table. :class:`Ledger` then splits the postings into scopes
(one per organisational unit and period) and pairs every period with its prior period.

>>> schema = LedgerSchema(kind="expense", date="posting_date", amount="amount", budget_line="gl_account",
...                       counterparty="supplier", unit="cost_centre", freq="Y")
>>> ledger = Ledger(postings, schema, budget=budget_df,
...                 budget_schema=BudgetSchema(budget_line="gl_account", amount="budget", unit="cost_centre",
...                                            period="year"))
>>> scope = ledger.scope(unit="Parks", period="2024")
"""
from __future__ import annotations

import dataclasses
from functools import cached_property
from typing import Callable, Iterable, List, Optional, Union

import numpy as np
import pandas as pd

from .affinity import AffinityIndex
from .scope import PLAN_GROWTH, Scope

ALL_UNITS = "ALL"


@dataclasses.dataclass
class LedgerSchema:
    """Column mapping of a posting table.

    kind            ``"expense"`` (spending against a budget) or ``"revenue"`` (sales against a plan)
    date            posting date column
    budget_line     column at the budget grain: GL account, cost element, product, category ...
    counterparty    vendor / supplier (expense) or customer (revenue) column
    amount          posting amount (required for expense ledgers; revenue: defaults to quantity x price)
    quantity, price unit quantity and unit price (required for revenue ledgers unless amount and quantity are given)
    unit            organisational unit column (cost centre, department, region ...); ``None`` = one unit
    period          period column; ``None`` derives the period from ``date`` with ``freq``
    freq            ``"Y"``, ``"Q"`` or ``"M"`` when the period is derived from the date
    txn_id, doc, invoice, invoice_date, description   optional posting attributes used by control tests and cards
    currency        currency prefix used in text, e.g. ``"$"``, ``"EUR "``
    dataset         ledger label used in scope ids
    """
    kind: str
    date: str
    budget_line: str
    counterparty: str
    amount: Optional[str] = None
    quantity: Optional[str] = None
    price: Optional[str] = None
    unit: Optional[str] = None
    period: Optional[str] = None
    freq: str = "Y"
    txn_id: Optional[str] = None
    doc: Optional[str] = None
    invoice: Optional[str] = None
    invoice_date: Optional[str] = None
    description: Optional[str] = None
    currency: str = "$"
    dataset: str = "LEDGER"

    def check(self, df: pd.DataFrame) -> "LedgerSchema":
        if self.kind not in ("expense", "revenue"):
            raise ValueError(f"kind must be 'expense' or 'revenue', got {self.kind!r}")
        if self.freq not in ("Y", "Q", "M"):
            raise ValueError(f"freq must be 'Y', 'Q' or 'M', got {self.freq!r}")
        if self.kind == "expense" and not self.amount:
            raise ValueError("an expense ledger needs an amount column")
        if self.kind == "revenue" and not (self.quantity and (self.price or self.amount)):
            raise ValueError("a revenue ledger needs a quantity column and a price or amount column")
        cols = [c for c in (self.date, self.budget_line, self.counterparty, self.amount, self.quantity, self.price,
                            self.unit, self.period, self.txn_id, self.doc, self.invoice, self.invoice_date,
                            self.description) if c]
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise ValueError(f"posting table lacks columns {miss}; available: {list(df.columns)}")
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "LedgerSchema":
        known = {f.name for f in dataclasses.fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown schema keys {sorted(extra)}")
        return cls(**d)


@dataclasses.dataclass
class BudgetSchema:
    """Column mapping of a budget table (one row per unit, period and budget line).

    Expense budgets need ``amount``. Revenue budgets need ``quantity`` and ``price``, or ``amount`` (the planned
    price is then the prior-period average price of the product).
    """
    budget_line: str
    amount: Optional[str] = None
    quantity: Optional[str] = None
    price: Optional[str] = None
    unit: Optional[str] = None
    period: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "BudgetSchema":
        return cls(**d)


def _period_labels(dates: pd.Series, freq: str) -> pd.Series:
    p = dates.dt.to_period(freq)
    if freq == "Y":
        return p.dt.year.astype(str)
    if freq == "Q":
        return p.astype(str)                       # 2024Q2
    return p.dt.strftime("%Y-%m")


def _bounds(label: str, freq: str, derived: bool, dates: pd.Series):
    if derived:
        per = pd.Period(label, freq=freq)
        return per.start_time.strftime("%Y-%m-%d"), per.end_time.strftime("%Y-%m-%d")
    return dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")


class Ledger:
    """A posting table plus its budget, split into scopes (unit x period).

    Parameters
    ----------
    postings : DataFrame with the columns named in ``schema``
    schema : LedgerSchema
    budget : DataFrame with the columns named in ``budget_schema``; ``None`` derives the budget from the prior
        period (expense: prior actual x (1 + growth) per budget line; revenue: prior quantity x (1 + growth) at the
        prior average price, per product)
    prior : ``"previous"`` (the preceding period present in the data), ``"last_year"`` (same period one year
        earlier; derived periods only) or a callable ``label -> label``
    growth : planned growth used when the budget is derived from the prior period
    """

    def __init__(self, postings: pd.DataFrame, schema: LedgerSchema, budget: Optional[pd.DataFrame] = None,
                 budget_schema: Optional[BudgetSchema] = None, prior: Union[str, Callable] = "previous",
                 growth: float = PLAN_GROWTH):
        self.schema = schema.check(postings)
        if budget is not None and budget_schema is None:
            raise ValueError("budget_schema is required when a budget table is given")
        self.budget_schema, self.growth, self._prior = budget_schema, growth, prior
        sc = schema
        df = postings.copy()
        df["_date"] = pd.to_datetime(df[sc.date], errors="coerce")
        df = df[df["_date"].notna()].copy()
        self._derived = sc.period is None
        df["_period"] = _period_labels(df["_date"], sc.freq) if self._derived else df[sc.period].astype(str)
        df["_unit"] = df[sc.unit].astype(str).str.strip() if sc.unit else ALL_UNITS
        df["_line"] = df[sc.budget_line].astype(str).str.strip()
        df["_party"] = df[sc.counterparty].fillna("UNKNOWN").astype(str).str.strip()
        if sc.kind == "revenue":
            q = pd.to_numeric(df[sc.quantity], errors="coerce").fillna(0.0)
            if sc.price:
                p = pd.to_numeric(df[sc.price], errors="coerce").fillna(0.0)
                a = pd.to_numeric(df[sc.amount], errors="coerce").fillna(q * p) if sc.amount else q * p
            else:
                a = pd.to_numeric(df[sc.amount], errors="coerce").fillna(0.0)
                p = a / q.replace(0, np.nan)
            df["_qty"], df["_price"], df["_amount"] = q, p.fillna(0.0), a
        else:
            df["_amount"] = pd.to_numeric(df[sc.amount], errors="coerce").fillna(0.0)
            df["_qty"] = 1.0
        df["_tid"] = df[sc.txn_id].astype(str) if sc.txn_id else "T" + pd.RangeIndex(len(df)).astype(str)
        if df["_tid"].duplicated().any():
            raise ValueError("txn_id values must be unique")
        self._df = df
        if budget is not None:
            self._budget = self._read_budget(budget)
        else:
            self._budget = None

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def read_csv(cls, path, schema: LedgerSchema, budget=None, budget_schema: Optional[BudgetSchema] = None,
                 **kw) -> "Ledger":
        """Read postings (and optionally the budget) from CSV or parquet files."""
        read = lambda p: pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
        b = read(budget) if isinstance(budget, (str, bytes)) or hasattr(budget, "__fspath__") else budget
        return cls(read(path), schema, budget=b, budget_schema=budget_schema, **kw)

    def _read_budget(self, b: pd.DataFrame) -> pd.DataFrame:
        bs, sc = self.budget_schema, self.schema
        need = [c for c in (bs.budget_line, bs.amount, bs.quantity, bs.price, bs.unit, bs.period) if c]
        miss = [c for c in need if c not in b.columns]
        if miss:
            raise ValueError(f"budget table lacks columns {miss}; available: {list(b.columns)}")
        out = pd.DataFrame({"_line": b[bs.budget_line].astype(str).str.strip()})
        out["_unit"] = b[bs.unit].astype(str).str.strip() if bs.unit else ALL_UNITS
        out["_period"] = b[bs.period].astype(str) if bs.period else None
        if sc.kind == "expense":
            if not bs.amount:
                raise ValueError("an expense budget needs an amount column")
            out["budget"] = pd.to_numeric(b[bs.amount], errors="coerce").fillna(0.0).values
        else:
            if bs.quantity and bs.price:
                out["bqty"] = pd.to_numeric(b[bs.quantity], errors="coerce").fillna(0.0).values
                out["bprice"] = pd.to_numeric(b[bs.price], errors="coerce").values
            elif bs.amount:
                out["budget"] = pd.to_numeric(b[bs.amount], errors="coerce").fillna(0.0).values
            else:
                raise ValueError("a revenue budget needs quantity and price, or amount")
        return out

    # ------------------------------------------------------------------ periods and units
    @property
    def kind(self) -> str:
        return self.schema.kind

    @property
    def periods(self) -> List[str]:
        return sorted(self._df["_period"].unique())

    @property
    def units(self) -> List[str]:
        return sorted(self._df["_unit"].unique())

    def prior_of(self, period: str) -> Optional[str]:
        if callable(self._prior):
            return self._prior(period)
        if self._prior == "last_year":
            if not self._derived:
                raise ValueError("prior='last_year' needs periods derived from dates (schema.period=None)")
            per = pd.Period(period, freq=self.schema.freq)
            steps = {"Y": 1, "Q": 4, "M": 12}[self.schema.freq]
            lab = _period_labels(pd.Series([(per - steps).start_time]), self.schema.freq).iat[0]
            return lab if lab in set(self.periods) else None
        ps = self.periods
        i = ps.index(period)
        return ps[i - 1] if i > 0 else None

    @cached_property
    def affinity(self) -> Optional[AffinityIndex]:
        """Counterparty-unit affinity across all units (expense ledgers with several units only)."""
        if self.kind != "expense" or len(self.units) < 2:
            return None
        return AffinityIndex.from_frame(self._df, period="_period", counterparty="_party", unit="_unit", amount="_amount")

    # ------------------------------------------------------------------ scopes
    def _txn_table(self, g: pd.DataFrame) -> pd.DataFrame:
        sc = self.schema
        col = lambda c, default: g[c].fillna("").astype(str).str.strip().values if c else default
        if sc.kind == "expense":
            t = pd.DataFrame({
                "txn_id": g["_tid"].values, "date": g["_date"].dt.strftime("%Y-%m-%d").values,
                "account": g["_line"].values, "vendor": g["_party"].values,
                "doc": col(sc.doc, g["_tid"].values), "invoice": col(sc.invoice, ""),
                "inv_date": (pd.to_datetime(g[sc.invoice_date], errors="coerce").dt.strftime("%Y-%m-%d").fillna("").values
                             if sc.invoice_date else ""),
                "doctype": col(sc.description, "Posting"), "amount": g["_amount"].values.astype(float)})
            t["qty"] = 1.0
            t["text"] = (t.vendor + " | " + t.account + " | " + t.doctype + " | invoice " + t.invoice
                         + " | " + t.date + " | amount " + t.amount.round(2).astype(str))
        else:
            t = pd.DataFrame({
                "txn_id": g["_tid"].values, "date": g["_date"].dt.strftime("%Y-%m-%d").values,
                "product": g["_line"].values, "customer": g["_party"].values,
                "doc": col(sc.doc, g["_tid"].values), "invoice": col(sc.invoice or sc.doc, g["_tid"].values),
                "doctype": col(sc.description, "Sales line"), "qty": g["_qty"].values.astype(float),
                "price": g["_price"].values.astype(float)})
            t["amount"] = g["_amount"].values.astype(float)
            t["text"] = (t["product"] + " | customer " + t.customer + " | invoice " + t.invoice + " | " + t.date
                         + " | qty " + t.qty.round(2).astype(str) + " @ " + t.price.round(2).astype(str))
        return t.reset_index(drop=True)

    def _budget_table(self, unit: str, period: str, cy: pd.DataFrame, py: pd.DataFrame) -> pd.DataFrame:
        g = self.growth
        if self._budget is None:                                  # derive the plan from the prior period
            if self.kind == "expense":
                b = py.groupby("account").amount.sum().clip(lower=0) * (1 + g)
                return b.rename("budget").reset_index()
            pq = py.groupby("product").agg(pq=("qty", "sum"), pr=("amount", "sum"))
            pq = pq[pq.pq > 0]
            b = pd.DataFrame({"product": pq.index, "bqty": pq.pq.values * (1 + g), "bprice": (pq.pr / pq.pq).values})
            b["budget"] = b.bqty * b.bprice
            return b.reset_index(drop=True)
        B = self._budget
        B = B[(B["_unit"] == unit) & ((B["_period"] == period) if B["_period"].notna().any() else True)]
        if self.kind == "expense":
            return (B.groupby("_line").budget.sum().rename("budget").reset_index()
                    .rename(columns={"_line": "account"}))
        if "bqty" in B:
            b = B.groupby("_line").agg(bqty=("bqty", "sum"), bprice=("bprice", "mean")).reset_index()
        else:
            b = B.groupby("_line").budget.sum().reset_index()
            ref = pd.concat([py, cy])
            avg = ref.groupby("product").amount.sum() / ref.groupby("product").qty.sum().replace(0, np.nan)
            b["bprice"] = b["_line"].map(avg)
            b = b[b.bprice.notna() & (b.bprice > 0)]
            b["bqty"] = b.budget / b.bprice
        b = b.rename(columns={"_line": "product"})
        b["budget"] = b.bqty * b.bprice
        return b[["product", "bqty", "bprice", "budget"]].reset_index(drop=True)

    def scope(self, unit: Optional[str] = None, period: Optional[str] = None, question: Optional[str] = None) -> Scope:
        """The scope of one unit and period (defaults: the only unit, the latest period with a prior period)."""
        units = self.units
        if unit is None:
            if len(units) > 1:
                raise ValueError(f"the ledger has {len(units)} units; pass one of {units[:10]}...")
            unit = units[0]
        unit = str(unit).strip()
        if unit not in units:
            raise KeyError(f"unknown unit {unit!r}")
        if period is None:
            cands = [p for p in self.periods if self.prior_of(p) is not None]
            if not cands:
                raise ValueError("no period has a prior period in the data")
            period = cands[-1]
        period = str(period)
        prior = self.prior_of(period)
        if prior is None:
            raise ValueError(f"period {period!r} has no prior period in the data")
        d = self._df
        gc = d[(d["_unit"] == unit) & (d["_period"] == period)]
        gp = d[(d["_unit"] == unit) & (d["_period"] == prior)]
        if not len(gc):
            raise ValueError(f"no postings for unit {unit!r} in period {period!r}")
        cy, py = self._txn_table(gc), self._txn_table(gp)
        budget = self._budget_table(unit, period, cy, py)
        if not len(budget) or budget.budget.sum() <= 0:
            raise ValueError(f"no positive budget for unit {unit!r} in period {period!r}")
        sc = self.schema
        name = unit if unit != ALL_UNITS else sc.dataset
        if question is None:
            question = (f"Why did spending of {name} in {period} deviate from its budget?" if sc.kind == "expense"
                        else f"Why did sales revenue of {name} in {period} deviate from plan?")
        start, end = _bounds(period, sc.freq, self._derived, gc["_date"])
        return Scope(sid=f"{sc.dataset}|{unit}|{period}", dataset=sc.dataset, kind=sc.kind, name=name, period=period,
                     question=question, currency=sc.currency,
                     dims=("account", "vendor") if sc.kind == "expense" else ("product", "customer"),
                     cy=cy, py=py, budget=budget, unit=unit, start=start, end=end, growth=self.growth,
                     affinity=self.affinity).validate()

    def scopes(self, units: Optional[Iterable[str]] = None, periods: Optional[Iterable[str]] = None,
               min_postings: int = 1) -> List[Scope]:
        """All scopes with a prior period, a positive budget and at least ``min_postings`` current postings."""
        out = []
        cnt = self._df.groupby(["_unit", "_period"]).size()
        for unit in (units or self.units):
            for period in (periods or self.periods):
                if self.prior_of(period) is None or cnt.get((unit, period), 0) < min_postings:
                    continue
                try:
                    out.append(self.scope(unit, period))
                except ValueError:
                    continue
        return out

    def __repr__(self) -> str:
        return (f"Ledger({self.schema.dataset!r}, kind={self.kind!r}, {len(self._df)} postings, "
                f"{len(self.units)} units, periods={self.periods})")


def from_frames(postings: pd.DataFrame, schema: LedgerSchema, budget: Optional[pd.DataFrame] = None,
                budget_schema: Optional[BudgetSchema] = None, **kw) -> List[Scope]:
    """Shortcut: ``Ledger(postings, schema, budget, budget_schema, **kw).scopes()``."""
    return Ledger(postings, schema, budget=budget, budget_schema=budget_schema, **kw).scopes()
