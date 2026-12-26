"""Build VarBench tasks from a ledger and compare localisers (TAVS vs. baselines, and a custom one)."""
import pandas as pd

from vera.bench import build_tasks, evaluate_localiser
from vera.demo import demo_revenue

ledger = demo_revenue()
tasks = build_tasks(ledger.scopes(), n_tasks=40, seed=0)
print(len(tasks), "tasks:", pd.Series([t["gold"]["type"] for t in tasks]).value_counts().to_dict())


def biggest_customer(scope, L, flags):
    g = L.groupby("customer").V.sum()
    c = g.abs().idxmax()
    return [dict(kind="elem", values={"customer": c}, g=float(g[c]), leaves=list(L.index[L.customer == c]))]


rows = {}
for name in ("TAVS", "TopContrib+CT", "Adtributor+CT", biggest_customer):
    r = evaluate_localiser(tasks, name)
    rows[name if isinstance(name, str) else name.__name__] = r[["hit@1", "hit@3", "mrr", "thit@1", "ev_hit"]].mean()
print(pd.DataFrame(rows).T.round(3))
