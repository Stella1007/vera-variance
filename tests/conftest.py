import re

import pandas as pd
import pytest

import vera
from vera.demo import demo_expense, demo_revenue


@pytest.fixture(scope="session")
def expense_ledger():
    return demo_expense()


@pytest.fixture(scope="session")
def revenue_ledger():
    return demo_revenue()


@pytest.fixture(scope="session")
def engine():
    return vera.VERA()


@pytest.fixture(scope="session")
def public_works(expense_ledger):
    return expense_ledger.scope(unit="Public Works", period="2024")


@pytest.fixture(scope="session")
def libraries(expense_ledger):
    return expense_ledger.scope(unit="Libraries", period="2024")


@pytest.fixture(scope="session")
def north(revenue_ledger):
    return revenue_ledger.scope(unit="North", period="2024-06")


def toy_expense(rows_cy, rows_py, budget, unit="Dept", dataset="TOY"):
    """Build a tiny expense ledger from (account, vendor, amount) tuples for the current and prior year."""
    recs = []
    for year, rows in ((2024, rows_cy), (2023, rows_py)):
        for i, (acct, vend, amt) in enumerate(rows):
            recs.append(dict(id=f"{year}-{i}", date=f"{year}-{1 + i % 12:02d}-15", account=acct, vendor=vend,
                             amount=amt, unit=unit))
    post = pd.DataFrame(recs)
    bud = pd.DataFrame([dict(unit=unit, year="2024", account=a, budget=b) for a, b in budget.items()])
    schema = vera.LedgerSchema(kind="expense", date="date", amount="amount", budget_line="account",
                               counterparty="vendor", unit="unit", txn_id="id", dataset=dataset)
    return vera.Ledger(post, schema, budget=bud,
                       budget_schema=vera.BudgetSchema(budget_line="account", amount="budget", unit="unit", period="year"))


NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")


def numbers(text):
    """Numbers written in a text (evidence tags removed)."""
    text = re.sub(r"\[[ET]\d+\]", "", text)
    out = []
    for m in NUM.finditer(text):
        tok = m.group().replace("$", "").replace(",", "").rstrip("%")
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out
