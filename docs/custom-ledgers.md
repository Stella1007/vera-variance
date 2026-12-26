# Using your own ledger

## Posting table

Any table with one row per posting works. Map its columns with `LedgerSchema`:

| field | required | meaning |
|---|---|---|
| `kind` | yes | `"expense"` (spending vs budget) or `"revenue"` (sales vs plan) |
| `date` | yes | posting date |
| `budget_line` | yes | column at the budget grain: GL account, cost element, product, category ... |
| `counterparty` | yes | vendor / supplier (expense) or customer (revenue) |
| `amount` | expense | posting amount |
| `quantity`, `price` | revenue | units and unit price (or `quantity` + `amount`) |
| `unit` | no | organisational unit: cost centre, department, region ... (default: one unit) |
| `period` | no | period column; otherwise periods are derived from `date` with `freq` |
| `freq` | no | `"Y"`, `"Q"` or `"M"` (default `"Y"`) |
| `txn_id` | no | unique posting id (default: row number) |
| `doc`, `invoice`, `invoice_date` | no | document and invoice attributes; they sharpen the duplicate-payment test |
| `description` | no | posting description / document type |
| `currency` | no | prefix used in text, e.g. `"$"`, `"EUR "` (default `"$"`) |
| `dataset` | no | label used in scope ids |

```python
schema = vera.LedgerSchema(kind="expense", date="posting_date", amount="amount", budget_line="gl_account",
                           counterparty="supplier", unit="department", freq="Y",
                           doc="document_no", invoice="invoice_no", invoice_date="invoice_date")
```

## Budget table

One row per unit, period and budget line, mapped with `BudgetSchema`:

```python
budget = vera.BudgetSchema(budget_line="gl_account", amount="budget", unit="department", period="fiscal_year")
ledger = vera.Ledger(postings, schema, budget=budget_df, budget_schema=budget)
```

- Expense budgets need `amount`.
- Revenue budgets need `quantity` and `price`, or `amount` (the planned price is then the average price of the
  product in the prior and current period).
- Period labels in the budget table must match the ledger's period labels (`"2024"` for `freq="Y"`, `"2024Q2"`
  for `"Q"`, `"2024-05"` for `"M"`, or your own period column's values).

**No budget table?** Leave `budget=None` and the plan is derived from the prior period: spending = prior actual ×
(1 + `growth`) per budget line; revenue = prior quantity × (1 + `growth`) at the prior average price, per product.

## Prior periods

Every scope compares a period with its prior period:

- `prior="previous"` (default): the preceding period present in the data;
- `prior="last_year"`: the same period one year earlier (derived periods only), typical for monthly sales;
- or any callable `label -> label`.

## Scopes

```python
ledger.units, ledger.periods          # what is in the data
ledger.scope(unit="Parks", period="2024")
ledger.scopes(min_postings=30)        # all scopes with a prior period and a positive budget
```

## Misposting test across units

The misposting test asks whether a vendor that is new to a unit is normally paid by another unit. With several
units, `Ledger` builds this **affinity index** from all postings and attaches it to every scope it creates. To use
a different history (for example several years), build an `AffinityIndex` yourself and pass it to
`VERA.analyze(scope, affinity=index)`:

```python
index = vera.AffinityIndex.from_frame(history_df, period="period", counterparty="vendor", unit="cost_centre",
                                      amount="amount")
```

## Building scopes directly

For full control, construct `vera.Scope` objects with the canonical columns listed in `vera.ledger.scope`
(`Scope.validate()` checks them). The paper's two public ledgers are loaded this way by
`vera.ledger.presets` (`load_pgh` / `pgh_scopes`, `load_retail` / `retail_scopes`).
