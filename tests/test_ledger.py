import pandas as pd
import pytest

import vera
from conftest import toy_expense


def test_demo_ledgers(expense_ledger, revenue_ledger):
    assert expense_ledger.units == ["Libraries", "Parks", "Public Works"]
    assert expense_ledger.periods == ["2023", "2024"]
    assert expense_ledger.prior_of("2024") == "2023" and expense_ledger.prior_of("2023") is None
    assert revenue_ledger.prior_of("2024-06") == "2023-06"            # prior="last_year"
    assert len(expense_ledger.scopes()) == 3 and len(revenue_ledger.scopes()) == 24


def test_scope_contents(public_works):
    s = public_works.validate()
    assert s.kind == "expense" and s.dims == ("account", "vendor") and s.unit == "Public Works"
    assert (s.start, s.end) == ("2024-01-01", "2024-12-31")
    assert set(s.cy.date.str[:4]) == {"2024"} and set(s.py.date.str[:4]) == {"2023"}
    assert s.budget.budget.sum() > 0


def test_revenue_plan_from_prior_period(north, revenue_ledger):
    b = north.budget
    assert {"product", "bqty", "bprice", "budget"} <= set(b.columns)
    assert (b.budget - b.bqty * b.bprice).abs().max() < 1e-6
    # plan = last year's quantity x 1.05 at last year's average price
    py = north.py.groupby("product").qty.sum()
    assert b.set_index("product").bqty.loc[py.index].values == pytest.approx(py.values * 1.05)


def test_budget_from_prior_period_for_expense():
    led = vera.Ledger(pd.DataFrame(dict(d=["2023-03-01", "2024-03-01"], a=[100.0, 130.0], acct=["X", "X"],
                                        v=["V1", "V1"])),
                      vera.LedgerSchema(kind="expense", date="d", amount="a", budget_line="acct", counterparty="v"))
    s = led.scope()
    assert s.budget.budget.iat[0] == pytest.approx(105.0)
    a = vera.VERA().analyze(s)
    assert a.variance == pytest.approx(25.0) and a.direction == "unfavorable"


def test_toy_ledger_and_single_driver():
    led = toy_expense(rows_cy=[("Rent", "Landlord", 1000.0)] * 12 + [("IT", "CloudCo", 900.0)] * 12,
                      rows_py=[("Rent", "Landlord", 1000.0)] * 12 + [("IT", "CloudCo", 600.0)] * 12,
                      budget={"Rent": 12000.0, "IT": 7200.0})
    a = vera.VERA().analyze(led.scope())
    assert a.variance == pytest.approx(3600.0)
    assert a.drivers[0].label.startswith("IT") or "CloudCo" in a.drivers[0].label
    assert a.drivers[0].type == "RATE" and a.drivers[0].variance == pytest.approx(3600.0)


def test_schema_errors():
    df = pd.DataFrame(dict(d=["2024-01-01"], a=[1.0], acct=["X"], v=["V"]))
    with pytest.raises(ValueError, match="kind"):
        vera.LedgerSchema(kind="cost", date="d", amount="a", budget_line="acct", counterparty="v").check(df)
    with pytest.raises(ValueError, match="lacks columns"):
        vera.Ledger(df, vera.LedgerSchema(kind="expense", date="d", amount="amount", budget_line="acct",
                                          counterparty="v"))
    with pytest.raises(ValueError, match="quantity"):
        vera.LedgerSchema(kind="revenue", date="d", budget_line="acct", counterparty="v", amount="a").check(df)
    with pytest.raises(ValueError, match="unknown schema keys"):
        vera.LedgerSchema.from_dict(dict(kind="expense", date="d", amount="a", budget_line="acct",
                                         counterparty="v", colour="red"))


def test_scope_errors(expense_ledger):
    with pytest.raises(ValueError, match="units"):
        expense_ledger.scope()
    with pytest.raises(KeyError):
        expense_ledger.scope(unit="Harbour Authority", period="2024")
    with pytest.raises(ValueError, match="no prior period"):
        expense_ledger.scope(unit="Parks", period="2023")


def test_validate_rejects_bad_scopes(public_works):
    s = public_works.copy()
    s.py = s.py.assign(txn_id=s.cy.txn_id.iat[0])
    with pytest.raises(ValueError):
        s.validate()


def test_from_frames_matches_ledger(expense_ledger):
    from vera.demo import EXPENSE_BUDGET_SCHEMA, EXPENSE_SCHEMA, _path
    sc = vera.from_frames(pd.read_csv(_path("demo_expense_postings.csv")), EXPENSE_SCHEMA,
                          budget=pd.read_csv(_path("demo_expense_budget.csv")), budget_schema=EXPENSE_BUDGET_SCHEMA)
    assert [s.sid for s in sc] == [s.sid for s in expense_ledger.scopes()]
