# Extending VERA

## Custom control tests

A control test is a function of a scope that returns the flagged current-period postings, either as a DataFrame with
`txn_id` (and optionally `amount`, `entity`) or an iterable of `(txn_id, entity, amount)`:

```python
import pandas as pd
import vera

def weekend_postings(scope):
    cy = scope.cy
    weekend = pd.to_datetime(cy.date).dt.day_of_week >= 5
    return cy[weekend & (cy.amount > 5_000)][["txn_id", "amount"]]

vera.register_control("WEEKEND", weekend_postings, kinds=("expense",), label="large posting dated on a weekend")
```

Once registered, the test

- runs after the built-in tests (a posting keeps the first test that flagged it),
- becomes a **driver type**: TAVS types a driver `WEEKEND` when the flagged postings explain at least half of it,
  and reports it as an additional finding from a quarter onwards,
- gets priority in ESR (flagged postings are retrieved first),
- is described on the evidence card with `label`.

`vera.unregister_control("WEEKEND")` removes it; `vera.registered_controls()` lists custom tests.

## Custom LLM backends

See [llm-backends.md](llm-backends.md#your-own-backend).

## Using the stages directly

Every stage is a plain function on a `Scope`:

```python
from vera.attribution import build_leaves, rule_flags, tavs, aggregate
from vera.evidence import esr, totals

L = build_leaves(scope)                 # leaf table: B, A, V, rate/price and volume components
flags = rule_flags(scope)               # control-test findings
drivers = tavs(scope, L, flags, K=5)    # typed drivers
evidence = esr(scope, L, drivers, k=10) # (txn_id, period, responsibility, driver index)
by_vendor = aggregate(L, "vendor")      # any dimension
```

`vera.explain.verify.verify_repair` verifies any text against a card; `vera.explain.template.render_template`
renders a card without an LLM.

## Custom localisers in the benchmark

`vera.bench.evaluate_localiser` accepts any function `f(scope, leaves, flags) -> drivers`, where a driver is a dict
with `values` (`{dimension: value}`), `g` (contribution) and optionally `type`:

```python
from vera.bench import build_tasks, evaluate_localiser

def biggest_vendor(scope, L, flags):
    g = L.groupby("vendor").V.sum()
    v = g.abs().idxmax()
    return [dict(kind="elem", values={"vendor": v}, g=float(g[v]), leaves=list(L.index[L.vendor == v]))]

evaluate_localiser(build_tasks(ledger.scopes(), 50), biggest_vendor).mean(numeric_only=True)
```
