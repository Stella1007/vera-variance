import numpy as np
import pytest

from vera.attribution.controls import rule_flags
from vera.attribution.identities import build_leaves
from vera.attribution.tavs import tavs
from vera.evidence.retrieval import esr, quotas, responsibility

# planted events of the synthetic demo ledgers: (ledger, unit, period, driver label, type)
PLANTED = [
    ("expense", "Parks", "2024", "Northside Power Co", "RATE"),
    ("expense", "Public Works", "2024", "Keystone Paving", "ONE_OFF"),
    ("expense", "Public Works", "2024", "Riverside Fleet Services", "MISPOST"),
    ("expense", "Libraries", "2024", "Archive Consulting", "UNDERSPEND"),
    ("expense", "Libraries", "2024", "Metro Office Supply", "DUPLICATE"),
    ("revenue", "North", "2024-06", "Summit Hotels", "ONE_OFF"),
    ("revenue", "North", "2024-06", "Alpine Grocers", "LOST"),
    ("revenue", "South", "2024-06", "Harbor Foods", "PRICE"),
]


@pytest.mark.parametrize("kind,unit,period,entity,typ", PLANTED)
def test_tavs_recovers_planted_events(kind, unit, period, entity, typ, expense_ledger, revenue_ledger, engine):
    led = expense_ledger if kind == "expense" else revenue_ledger
    a = engine.analyze(led.scope(unit=unit, period=period))
    hits = [d for d in a.drivers[:3] if entity in d.label]
    assert hits, [d.label for d in a.drivers]
    assert hits[0].type == typ


def test_quotas():
    drv = [dict(g=g) for g in (100.0, -50.0, 10.0)]
    q = quotas(drv, 10)
    assert q.sum() == 10 and (q >= 1).all() and q[0] >= q[1] >= q[2]
    assert quotas(drv, 2).sum() == 2
    assert len(quotas([], 5)) == 0


def test_esr_budget_and_responsibility(public_works):
    s = public_works
    L = build_leaves(s)
    drv = tavs(s, L, rule_flags(s))
    ev = esr(s, L, drv, k=10)
    assert 0 < len(ev) <= 10
    assert len({e[0] for e in ev}) == len(ev)                   # no posting twice
    for d in drv:
        r = responsibility(s, L, d)
        assert (r.x >= -1e-9).all() if len(r) else True
    # the one-off driver is evidenced by the exceptional posting itself
    first = [e for e in ev if e[3] == 0][0]
    assert s.cy.set_index("txn_id").loc[first[0]].amount == pytest.approx(118500.0)


def test_decrease_is_evidenced_by_prior_postings(libraries, engine):
    a = engine.analyze(libraries)
    under = next(d for d in a.drivers if d.type == "UNDERSPEND")
    items = [e for e in a.evidence if e.supports == under.tag]
    assert items and all(e.period == "prior" for e in items)


def test_drivers_are_deterministic(public_works, engine):
    a1, a2 = engine.analyze(public_works), engine.analyze(public_works)
    assert [d.label for d in a1.drivers] == [d.label for d in a2.drivers]
    assert np.allclose([d.variance for d in a1.drivers], [d.variance for d in a2.drivers])
