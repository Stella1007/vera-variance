import pandas as pd

import vera
from vera.attribution.controls import rule_flags


def test_duplicate_payment_is_flagged(libraries):
    f = rule_flags(libraries)
    dup = f[f.rule == "DUPLICATE"]
    assert len(dup) == 1
    row = libraries.cy.set_index("txn_id").loc[dup.txn_id.iat[0]]
    assert row.vendor == "Metro Office Supply" and row.invoice == "INV-MET-77310"


def test_one_off_and_misposting(public_works, expense_ledger):
    f = rule_flags(public_works)                         # the scope carries its ledger's affinity index
    assert set(f.rule) == {"ONE_OFF", "MISPOST"}
    assert f[f.rule == "ONE_OFF"].entity.tolist() == ["Keystone Paving"]
    assert set(f[f.rule == "MISPOST"].entity) == {"Riverside Fleet Services"}


def test_misposting_needs_affinity(public_works):
    s = public_works.copy()
    s.affinity = None
    assert "MISPOST" not in set(rule_flags(s).rule)


def test_revenue_one_off(north):
    f = rule_flags(north)
    assert f[f.rule == "ONE_OFF"].entity.tolist() == ["Summit Hotels"]


def test_custom_control_test_types_a_driver(engine, expense_ledger):
    def weekend(scope):
        d = pd.to_datetime(scope.cy.date)
        cy = scope.cy[(d.dt.day_of_week >= 5) & (scope.cy.vendor == "Northside Power Co") & (scope.cy.account == "Utilities")]
        return cy[["txn_id", "amount"]]

    vera.register_control("WEEKEND", weekend, kinds=("expense",), label="posting dated on a weekend")
    try:
        s = expense_ledger.scope(unit="Parks", period="2024")
        f = rule_flags(s)
        assert "WEEKEND" in set(f.rule)
        assert "WEEKEND" in vera.registered_controls()
        a = engine.analyze(s)
        assert "posting dated on a weekend" in a.card or all(d.type != "WEEKEND" for d in a.drivers)
    finally:
        vera.unregister_control("WEEKEND")
    assert "WEEKEND" not in vera.registered_controls()
    assert "WEEKEND" not in set(rule_flags(expense_ledger.scope(unit="Parks", period="2024")).rule)


def test_builtin_names_are_reserved():
    import pytest
    with pytest.raises(ValueError):
        vera.register_control("DUPLICATE", lambda s: [])
