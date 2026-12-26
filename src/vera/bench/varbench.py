"""Build VarBench-style tasks from any list of scopes and score localisers on them.

A task injects one controlled driver (with a known type, entity and evidence) into a real scope; the natural
variance of the scope stays as a distractor. This is how the paper's benchmark was built from two public ledgers,
and the same procedure works for your own ledgers:

>>> from vera.bench.varbench import build_tasks, evaluate_localiser
>>> tasks = build_tasks(ledger.scopes(), n_tasks=50, seed=0)
>>> evaluate_localiser(tasks, "TAVS").mean(numeric_only=True)
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..attribution.controls import rule_flags
from ..attribution.identities import build_leaves
from ..attribution.tavs import common_typing, tavs
from ..baselines.localisation import adtributor, top_contribution
from ..evidence.retrieval import esr
from .inject import PGH_TYPES, RETAIL_TYPES, inject, materiality_base
from .metrics import ev_metrics, loc_metrics

TYPES = {"expense": PGH_TYPES, "revenue": RETAIL_TYPES}


def build_tasks(scopes: Sequence, n_tasks: int, types: Optional[Dict[str, List[str]]] = None,
                m_range=(0.7, 1.5), seed: int = 0, other_pool: Optional[pd.DataFrame] = None,
                max_tries: int = 40) -> List[dict]:
    """Inject ``n_tasks`` drivers into the given scopes, cycling through the driver types of each ledger kind.

    ``m_range`` is the injected magnitude relative to the largest natural driver of the scope. The misposting type
    needs ``other_pool`` (postings of other units, expense columns); without it the type is skipped.
    """
    rng = np.random.default_rng(seed)
    scopes = list(scopes)
    if not scopes:
        return []
    kinds = {s.kind for s in scopes}
    types = {k: [t for t in (types or TYPES)[k] if t != "MISPOST" or other_pool is not None] for k in kinds}
    order = rng.permutation(len(scopes))
    bases, tasks = {}, []
    i = j = fails = 0
    while len(tasks) < n_tasks and j < max_tries * n_tasks:
        sc = scopes[order[j % len(scopes)]]
        ts = types[sc.kind]
        it = ts[(i + fails // (2 * len(scopes))) % len(ts)]
        j += 1
        m = float(rng.uniform(*m_range))
        if sc.sid not in bases:
            bases[sc.sid] = materiality_base(sc)
        r = inject(sc, it, m, rng, other_pool=other_pool, base=bases[sc.sid])
        if r is None:
            fails += 1
            continue
        s2, gold = r
        tasks.append(dict(task_id=f"{sc.dataset}-{i:04d}", scope=s2, gold=gold, base=sc.sid))
        i += 1
    return tasks


LOCALISERS: Dict[str, Callable] = {
    "TAVS": lambda s, L, f: tavs(s, L, f),
    "TopContrib": lambda s, L, f: top_contribution(s, L),
    "TopContrib+CT": lambda s, L, f: common_typing(s, L, f, top_contribution(s, L)),
    "Adtributor": lambda s, L, f: adtributor(s, L),
    "Adtributor+CT": lambda s, L, f: common_typing(s, L, f, adtributor(s, L)),
}


def evaluate_localiser(tasks: Iterable[dict], localiser: Union[str, Callable] = "TAVS", affinity=None,
                       evidence_k: int = 10) -> pd.DataFrame:
    """Score a localiser (name from ``LOCALISERS`` or ``f(scope, leaves, flags) -> drivers``) on tasks.

    Returns one row per task with Hit@k, MRR, type accuracy and typed Hit@k, plus the ESR evidence metrics of the
    localiser's drivers (precision, gold hit, variance-weighted recall).
    """
    fn = LOCALISERS[localiser] if isinstance(localiser, str) else localiser
    rows = []
    for t in tasks:
        s, gold = t["scope"], t["gold"]
        L = build_leaves(s)
        flags = rule_flags(s, affinity)
        drv = fn(s, L, flags)
        row = dict(task_id=t["task_id"], type=gold["type"], **loc_metrics(drv, gold))
        row.update({f"ev_{k}" if not k.startswith("ev_") else k: v
                    for k, v in ev_metrics(esr(s, L, drv, k=evidence_k), gold).items()})
        rows.append(row)
    return pd.DataFrame(rows)
