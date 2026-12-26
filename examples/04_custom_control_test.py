"""Add a custom control test: large payments in round thousands."""
import vera
from vera.demo import demo_expense


def round_thousands(scope):
    cy = scope.cy
    hit = (cy.amount >= 10_000) & ((cy.amount % 1_000).abs() < 1e-9)
    return cy[hit][["txn_id", "amount"]]


vera.register_control("ROUND_AMOUNT", round_thousands, kinds=("expense",), label="large round-amount payment")
print("registered:", list(vera.registered_controls()))

engine = vera.VERA()
for unit in ("Public Works", "Libraries"):
    a = engine.analyze(demo_expense().scope(unit=unit, period="2024"))
    print(f"\n{unit}: control findings {a.flags.rule.value_counts().to_dict()}")
    for d in a.drivers:
        print(f"  {d.tag} {d.label:45s} {d.type:12s} {d.variance:>12,.0f}  {d.control_findings or ''}")

vera.unregister_control("ROUND_AMOUNT")
