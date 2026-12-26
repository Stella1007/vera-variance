# Getting started

## Install

From the repository root:

```bash
pip install -e .                 # add ".[llama]" for local GGUF models
```

## Run the demo

The package ships two small **synthetic** ledgers with planted events (a rate increase, a one-off payment, a
duplicate payment, a misposting, an ended contract; a price concession, a lost customer, an exceptional order):

```bash
vera demo                         # city departments, FY2024 vs budget
vera demo --ledger revenue        # wholesale sales, June 2024 vs plan
vera demo --unit Libraries --format json
```

## First analysis in Python

```python
import vera
from vera.demo import demo_expense

ledger = demo_expense()
print(ledger)                                         # 3 units, periods 2023-2024
scope = ledger.scope(unit="Public Works", period="2024")

engine = vera.VERA()                                  # template mode: no LLM needed
analysis = engine.analyze(scope)
print(analysis.to_markdown())                         # totals, drivers, evidence
print(analysis.card)                                  # exactly what an LLM would see

explanation = engine.explain(analysis)
print(explanation.text)

print(engine.ask(analysis, "Which vendors caused the overspend?").text)
```

## Add an LLM

```python
engine = vera.VERA(llm="llama-cpp:models/qwen1.5b.gguf")      # pip install -e ".[llama]"
engine = vera.VERA(llm="openai:gpt-4o-mini")                  # OPENAI_API_KEY
engine = vera.VERA(llm="openai:qwen2.5:7b@http://localhost:11434/v1")   # Ollama
result = engine.explain(scope)
print(result.text, result.verification)
```

See [custom-ledgers.md](custom-ledgers.md) for loading your own data, [concepts.md](concepts.md) for the
methods and [cli.md](cli.md) for the command line.
