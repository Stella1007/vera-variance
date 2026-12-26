"""Presets for the two public ledgers used in the paper.

PGH    City of Pittsburgh general ledger ("Checkbook Data", https://fiscalfocus.pittsburghpa.gov/d/t8t2-4b5n).
       Budget = adopted operating budget (ledger type B4), actual = posted expenditure lines (ledger type AA).
       Scope = cost centre x fiscal year, non-personnel operating accounts of the General Fund.
RETAIL UCI Online Retail II (https://archive.ics.uci.edu/dataset/502/online+retail+ii). Scope = country x month
       (2011); budget = prior-year same-month quantity x (1 + g) at the prior-year average unit price, per product.

Both presets return standard :class:`~vera.ledger.scope.Scope` objects; any other ledger can be loaded with
:func:`vera.ledger.from_frames`.
"""
from __future__ import annotations

import pandas as pd

from .affinity import AffinityIndex
from .scope import PLAN_GROWTH, Scope

NONPERSONNEL = ["Supplies", "Professional & Technical Servi", "Property Services",
                "Other Services", "Property", "Miscellaneous"]
RETAIL_NONPRODUCT = {"POST", "DOT", "M", "C2", "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2",
                     "D", "S", "PADS", "B", "CRUK", "TEST001", "TEST002", "m", "gift_0001_10",
                     "gift_0001_20", "gift_0001_30", "gift_0001_40", "gift_0001_50"}


# ----------------------------------------------------------------------------------- PGH
def load_pgh(path):
    df = pd.read_parquet(path)
    df = df[df.fund_code == "11101"].copy()
    df["actual"] = pd.to_numeric(df.actual_ledger_amount, errors="coerce").fillna(0.0)
    df["bud"] = pd.to_numeric(df.budget_general_amount, errors="coerce").fillna(0.0)
    df = df[df.tax_description.isin(NONPERSONNEL)]
    df["fy"] = df.fiscal_year.astype(int)
    return df


def _pgh_txn_table(g):
    t = pd.DataFrame({
        "txn_id": "P" + g.index.astype(str),
        "date": pd.to_datetime(g.general_ledger_date).dt.strftime("%Y-%m-%d"),
        "account": g.object_account_description.str.strip().values,
        "vendor": g.explanation_alpha_name.fillna("UNKNOWN").str.strip().values,
        "doc": g.document_number.astype(str).values,
        "invoice": g.invoice_number.fillna("").astype(str).values,
        "inv_date": pd.to_datetime(g.invoice_date).dt.strftime("%Y-%m-%d").fillna("").values,
        "doctype": g.document_type_description.fillna("").values,
        "amount": g.actual.values.astype(float),
    })
    t["qty"] = 1.0
    t["text"] = (t.vendor + " | " + t.account + " | " + t.doctype + " | invoice " + t.invoice
                 + " | " + t.date + " | amount " + t.amount.round(2).astype(str))
    return t.reset_index(drop=True)


def pgh_scopes(df, years=(2023, 2024), min_txn=30, min_budget=3e5):
    out = []
    aa, b4 = df[df.ledger_type == "AA"], df[df.ledger_type == "B4"]
    for fy in years:
        cy_all, py_all, b_all = aa[aa.fy == fy], aa[aa.fy == fy - 1], b4[b4.fy == fy]
        for cc, g in cy_all.groupby("cost_center_job"):
            b = b_all[b_all.cost_center_job == cc]
            p = py_all[py_all.cost_center_job == cc]
            if len(g) < min_txn or b.bud.sum() < min_budget or len(p) < min_txn:
                continue
            budget = (b.groupby(b.object_account_description.str.strip()).bud.sum()
                      .rename("budget").reset_index().rename(columns={"object_account_description": "account"}))
            name = cc.strip().title()
            out.append(Scope(
                sid=f"PGH|{cc.strip()}|{fy}", dataset="PGH", kind="expense", name=name, period=f"FY{fy}",
                question=f"Why did non-personnel spending of {name} in FY{fy} deviate from its adopted budget?",
                currency="$", dims=("account", "vendor"),
                cy=_pgh_txn_table(g), py=_pgh_txn_table(p), budget=budget,
                unit=cc.strip(), start=f"{fy}-01-01", end=f"{fy}-12-31", subject="Non-personnel spending"))
    return out


def pgh_affinity(df):
    """Where each vendor is paid: fiscal year -> vendor -> amount per cost centre (vendor-unit affinity test)."""
    aa = df[(df.ledger_type == "AA") & (df.actual > 0)].copy()
    aa["cc"] = aa.cost_center_job.str.strip(); aa["v"] = aa.explanation_alpha_name.fillna("UNKNOWN").str.strip()
    aa["period"] = "FY" + aa.fy.astype(str)
    return AffinityIndex.from_frame(aa, period="period", counterparty="v", unit="cc", amount="actual")


# -------------------------------------------------------------------------------- RETAIL
def load_retail(path):
    df = pd.read_parquet(path)
    df = df[~df.Invoice.str.startswith("C") & (df.Quantity > 0) & (df.Price > 0)]
    df = df[~df.StockCode.isin(RETAIL_NONPRODUCT)]
    df["CustomerID"] = df.CustomerID.fillna(-1).astype(int).astype(str).replace("-1", "GUEST")
    df["Description"] = df.Description.str.strip().str.upper()
    df["ym"] = df.InvoiceDate.dt.strftime("%Y-%m")
    return df


def _retail_txn_table(g):
    t = pd.DataFrame({
        "txn_id": "R" + g.index.astype(str),
        "date": g.InvoiceDate.dt.strftime("%Y-%m-%d").values,
        "product": (g.StockCode.astype(str) + " " + g.Description.astype(str)).values,
        "customer": ("C" + g.CustomerID.astype(str)).values,
        "doc": g.Invoice.astype(str).values,
        "invoice": g.Invoice.astype(str).values,
        "doctype": "Sales invoice line",
        "qty": g.Quantity.values.astype(float),
        "price": g.Price.values.astype(float),
    })
    t["amount"] = t.qty * t.price
    t["text"] = (t["product"] + " | customer " + t.customer + " | invoice " + t.invoice + " | " + t.date
                 + " | qty " + t.qty.astype(int).astype(str) + " @ " + t.price.round(2).astype(str))
    return t.reset_index(drop=True)


def retail_scopes(df, months=tuple("2011-%02d" % m for m in range(1, 12)), min_lines=150, exclude=("United Kingdom",)):
    out = []
    months = list(months)
    for ym in months:
        py_ym = str(int(ym[:4]) - 1) + ym[4:]
        cy_m, py_m = df[df.ym == ym], df[df.ym == py_ym]
        for country, g in cy_m.groupby("Country"):
            if country in exclude:
                continue
            p = py_m[py_m.Country == country]
            if len(g) < min_lines or len(p) < min_lines:
                continue
            cy, py = _retail_txn_table(g), _retail_txn_table(p)
            pq = py.groupby("product").agg(pq=("qty", "sum"), pr=("amount", "sum"))
            budget = pd.DataFrame({"product": pq.index, "bqty": pq.pq.values * (1 + PLAN_GROWTH),
                                   "bprice": (pq.pr / pq.pq).values})
            budget["budget"] = budget.bqty * budget.bprice
            mon = pd.Timestamp(ym + "-01").strftime("%B %Y")
            out.append(Scope(
                sid=f"RETAIL|{country}|{ym}", dataset="RETAIL", kind="revenue", name=country, period=ym,
                question=f"Why did sales revenue from {country} in {mon} deviate from plan?",
                currency="GBP ", dims=("product", "customer"), cy=cy, py=py, budget=budget,
                unit=country, start=ym + "-01", end=(pd.Timestamp(ym + "-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"),
                growth=PLAN_GROWTH, subject="Sales revenue"))
    return out
