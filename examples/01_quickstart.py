"""Quick start: analyse and explain a variance in the bundled synthetic city ledger (no LLM needed)."""
import vera
from vera.demo import demo_expense

ledger = demo_expense()
print(ledger)

scope = ledger.scope(unit="Public Works", period="2024")
engine = vera.VERA()                                    # template mode; pass llm=... to use a language model

analysis = engine.analyze(scope)
print(analysis.to_markdown())
print("\nEvidence card given to the LLM:\n" + analysis.card)

explanation = engine.explain(analysis)
print("\nExplanation:\n" + explanation.text)

for q in ("Which vendors caused the overspend?", "Was anything paid twice?", "What should I review first?"):
    a = engine.ask(analysis, q)
    print(f"\nQ: {q}  [intent: {a.intent}]\nA: {a.text}")
