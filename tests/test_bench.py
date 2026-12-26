import numpy as np

from vera.bench import build_tasks, evaluate_localiser, inject, materiality_base
from vera.bench.metrics import loc_metrics
from vera.bench.noise import KINDS, perturb


def test_build_tasks_cycles_types(revenue_ledger):
    tasks = build_tasks(revenue_ledger.scopes(), 10, seed=1)
    assert len(tasks) == 10
    assert {t["gold"]["type"] for t in tasks} == {"PRICE", "VOLUME", "DUPLICATE", "ONE_OFF", "LOST"}
    for t in tasks:
        g = t["gold"]
        assert g["entities"] and len(g["txns"]) == len(g["deltas"]) and g["period"] in ("cy", "py")
        t["scope"].validate()


def test_injection_is_found(expense_ledger):
    s = expense_ledger.scope(unit="Parks", period="2024")
    r = inject(s, "DUPLICATE", 1.0, np.random.default_rng(3), base=materiality_base(s))
    assert r is not None
    s2, gold = r
    assert len(s2.cy) == len(s.cy) + len(gold["txns"])
    res = evaluate_localiser([dict(task_id="t", scope=s2, gold=gold)], "TAVS")
    assert res["hit@3"].iat[0] == 1.0


def test_evaluate_localisers(expense_ledger):
    tasks = build_tasks(expense_ledger.scopes(), 8, seed=0)
    for m in ("TAVS", "TopContrib+CT", "Adtributor+CT"):
        r = evaluate_localiser(tasks, m)
        v = r[["hit@1", "mrr", "ev_hit"]]
        assert len(r) == 8 and ((v >= 0) & (v <= 1)).all().all()


def test_loc_metrics():
    gold = dict(type="ONE_OFF", entities={"Acme"})
    drv = [dict(values={"vendor": "Other"}, type="RATE"), dict(values={"vendor": "Acme"}, type="ONE_OFF")]
    m = loc_metrics(drv, gold)
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["mrr"] == 0.5 and m["thit@3"] == 1


def test_perturbations_keep_scopes_valid(public_works):
    rng = np.random.default_rng(0)
    for k in KINDS:
        perturb(public_works, k, 0.2, rng).validate()
