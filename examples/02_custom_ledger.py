"""Load your own ledger: map the columns of a posting table and a budget table, then report every scope.

The CSV files used here are the synthetic demo files shipped with the package; replace them with your own.
"""
import json

import pandas as pd

import vera
from vera.demo import _path

postings = pd.read_csv(_path("demo_expense_postings.csv"))
budget = pd.read_csv(_path("demo_expense_budget.csv"))

schema = vera.LedgerSchema(
    kind="expense", date="posting_date", amount="amount", budget_line="gl_account", counterparty="supplier",
    unit="department", freq="Y", txn_id="posting_id", doc="document_no", invoice="invoice_no",
    invoice_date="invoice_date", description="description", currency="$", dataset="CITY")
budget_schema = vera.BudgetSchema(budget_line="gl_account", amount="budget", unit="department", period="fiscal_year")

ledger = vera.Ledger(postings, schema, budget=budget, budget_schema=budget_schema)
engine = vera.VERA()

rows = []
for scope in ledger.scopes():
    a = engine.analyze(scope)
    top = a.drivers[0]
    rows.append(dict(unit=scope.unit, period=scope.period, budget=a.budget, actual=a.actual, variance=a.variance,
                     direction=a.direction, top_driver=top.label, top_type=top.type))
print(pd.DataFrame(rows).round(0).to_string(index=False))

result = engine.explain(ledger.scope(unit="Libraries", period="2024"))
with open("libraries_2024.json", "w") as f:
    f.write(result.to_json(indent=2))
with open("libraries_2024.md", "w") as f:
    f.write(result.to_markdown())
print("\nwritten libraries_2024.json and libraries_2024.md")
print(json.dumps({k: v for k, v in json.loads(result.to_json())["analysis"]["totals"].items()}, indent=2))
