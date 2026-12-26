"""A sales ledger without a budget table: the plan is last year's same month + 5 % at last year's prices."""
import vera
from vera.demo import demo_revenue

ledger = demo_revenue()
engine = vera.VERA()
for unit in ledger.units:
    a = engine.analyze(ledger.scope(unit=unit, period="2024-06"))
    print(a.to_markdown(), "\n")
    print(engine.explain(a).text, "\n")
    print(engine.ask(a, "Which customers pulled the region below plan?").text, "\n")
