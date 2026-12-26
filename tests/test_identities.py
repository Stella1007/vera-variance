import numpy as np
import pytest

from vera.attribution.identities import aggregate, build_leaves, direction_label


@pytest.mark.parametrize("fixture", ["public_works", "libraries", "north"])
def test_decomposition_closes_exactly(fixture, request):
    s = request.getfixturevalue(fixture)
    L = build_leaves(s)
    # every leaf: rate/price + volume = variance
    assert np.allclose(L.c_rate + L.c_vol, L.V, atol=1e-6)
    # totals: allocated budget equals the budget, actual equals the postings
    assert L.B.sum() == pytest.approx(s.budget.budget.sum(), rel=1e-9)
    assert L.A.sum() == pytest.approx(s.cy.amount.sum(), rel=1e-9)
    assert L.V.sum() == pytest.approx(s.cy.amount.sum() - s.budget.budget.sum(), rel=1e-9)


def test_revenue_mix_split_closes(north):
    L = build_leaves(north)
    g = aggregate(L, "product")
    assert np.allclose(g.c_mix + g.c_qty, g.c_vol, atol=1e-6)


@pytest.mark.parametrize("alloc", ["amount", "count", "equal", "blend"])
def test_budget_allocation_rules_preserve_budget(public_works, alloc):
    L = build_leaves(public_works, alloc=alloc)
    assert L.B.sum() == pytest.approx(public_works.budget.budget.sum(), rel=1e-9)


def test_direction_labels():
    assert direction_label("expense", 10) == "unfavorable"
    assert direction_label("expense", -10) == "favorable"
    assert direction_label("revenue", 10) == "favorable"
    assert direction_label("revenue", -10) == "unfavorable"
    assert direction_label("revenue", 0) == "on budget"
