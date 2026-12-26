"""Small synthetic ledgers bundled with the package, for trying VERA without downloading data.

All names are invented. The planted events are listed in ``examples/data/make_demo_data.py``.
"""
from __future__ import annotations

from importlib import resources

import pandas as pd

from .ledger.schema import BudgetSchema, Ledger, LedgerSchema

EXPENSE_SCHEMA = LedgerSchema(kind="expense", date="posting_date", amount="amount", budget_line="gl_account",
                              counterparty="supplier", unit="department", freq="Y", txn_id="posting_id",
                              doc="document_no", invoice="invoice_no", invoice_date="invoice_date",
                              description="description", currency="$", dataset="CITY")
EXPENSE_BUDGET_SCHEMA = BudgetSchema(budget_line="gl_account", amount="budget", unit="department", period="fiscal_year")
REVENUE_SCHEMA = LedgerSchema(kind="revenue", date="invoice_date", quantity="quantity", price="unit_price",
                              budget_line="sku", counterparty="customer", unit="region", freq="M", txn_id="line_id",
                              invoice="invoice_no", currency="EUR ", dataset="WHOLESALE")


def _path(name: str):
    return resources.files("vera") / "data" / name


def demo_expense() -> Ledger:
    """City departments, FY2023-FY2024, with an adopted budget per department and GL account."""
    post = pd.read_csv(_path("demo_expense_postings.csv"))
    bud = pd.read_csv(_path("demo_expense_budget.csv"))
    return Ledger(post, EXPENSE_SCHEMA, budget=bud, budget_schema=EXPENSE_BUDGET_SCHEMA)


def demo_revenue() -> Ledger:
    """Wholesale sales by region and month, 2023-2024; plan = same month last year + 5 % at last year's prices."""
    return Ledger(pd.read_csv(_path("demo_revenue_lines.csv")), REVENUE_SCHEMA, prior="last_year")
