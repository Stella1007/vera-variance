# VERA

VERA explains budget-to-actual variances in financial ledgers with a language model and checks the explanation
against the ledger. It is the code for the paper *Evidence-Grounded Large Language Models for Explainable Financial
Variance Analysis*.

The variance decomposition, the driver search and the evidence selection are deterministic. The language model
receives an evidence card (totals, typed drivers and the supporting postings) and writes the explanation. A
verifier then parses every numeric claim, checks it against the card, repairs wrong citations, fields, entities,
amounts and directions, and removes sentences it cannot support.

```text
$ vera demo --format text
Actual spending of $699,487 against a budget of $587,300 gives a variance of $112,187 (19.1% of budget,
unfavorable) [E0]. Keystone Paving / Maintenance contributed $114,001 (unfavorable; 101.6% of the total variance),
attributed to a one-off unusually large transaction [E1][T1].
```

`[E1]` refers to a driver on the evidence card and `[T1]` to the ledger posting that supports it.

## Features

- Exact variance identities: rate and volume for expense ledgers; price, volume and mix for revenue ledgers.
- Control tests for duplicate payments, mispostings (vendor booked to an unusual unit) and one-off postings.
  Custom tests can be registered.
- TAVS (typed additive variance search): localises drivers and assigns a type (rate, price, volume, new,
  underspend, lost customer, duplicate, misposting, one-off).
- ESR (evidence-sufficient retrieval): selects postings by their contribution to each driver's variance; decreases
  are supported by prior-period postings that did not recur.
- Verification and repair of LLM output, followed by a strict final check of the returned text.
- Works without an LLM (template output), with local GGUF models through llama.cpp, or with any OpenAI-compatible
  endpoint (OpenAI, vLLM, Ollama, LM Studio).
- Generic loader for posting and budget tables, a command-line interface, and a benchmark builder (VarBench) with
  the baselines used in the paper.

## Installation

Python 3.10 or newer. From the repository root:

```bash
pip install -e .                  # core (numpy, pandas)
pip install -e ".[llama]"         # local GGUF models
pip install -e ".[parquet]"       # parquet input
pip install -e ".[experiments]"   # everything needed to reproduce the paper
pip install -e ".[dev]"           # tests and linting
```

## Quick start

The package includes two small synthetic ledgers with known events (a rate increase, a one-off payment, a
duplicate payment, a misposting and an ended contract in the expense ledger; a price concession, a lost customer
and a large order in the sales ledger).

```bash
vera demo
vera demo --ledger revenue
```

```python
import vera
from vera.demo import demo_expense

ledger = demo_expense()
scope = ledger.scope(unit="Libraries", period="2024")

engine = vera.VERA()                      # no LLM
analysis = engine.analyze(scope)
for d in analysis.drivers:
    print(d.tag, d.label, d.type, round(d.variance))
# E1 Professional Services / Archive Consulting UNDERSPEND -68022
# E2 Metro Office Supply / Supplies DUPLICATE 39514
# ...

print(analysis.card)                      # the evidence card passed to the LLM
print(engine.explain(analysis).text)
print(engine.ask(analysis, "Was anything paid twice?").text)
```

With a language model:

```python
engine = vera.VERA(llm="llama-cpp:models/qwen1.5b.gguf")
# engine = vera.VERA(llm="openai:gpt-4o-mini")
# engine = vera.VERA(llm="openai:qwen2.5:7b@http://localhost:11434/v1")

result = engine.explain(scope)
result.text           # verified explanation with [E*][T*] citations
result.raw            # model output before verification
result.verification   # supported claims, repairs, removed sentences
result.to_markdown()  # report with driver and evidence tables
result.to_json()
```

Example of what the verifier changes (`examples/03_llm_backends.py`). Model output:

> Libraries spent $476,457 against a budget of $530,100, so the variance of -$53,643 is unfavorable [E0]. The end
> of the Archive Consulting engagement saved $70,000 [E1][T1]. Metro Office Supply was paid twice for one invoice,
> which added $39,514 [E2][T6]. Acme Print also charged $1,250,000 for printing.

Returned text:

> Libraries spent $476,457 against a budget of $530,100, so the variance of -$53,643 is favorable [E0]. The end of
> the Archive Consulting engagement saved $68,022 (Professional Services / Archive Consulting) [E1][T1]. Metro
> Office Supply was paid twice for one invoice, which added $39,514 (Metro Office Supply / Supplies) [E2][T6].

The direction and the amount are corrected from the card, and the sentence about a supplier that is not in the
ledger is removed.

## Using your own data

```python
import pandas as pd
import vera

schema = vera.LedgerSchema(
    kind="expense",                  # or "revenue" (needs quantity and price or amount)
    date="posting_date",
    amount="amount",
    budget_line="gl_account",        # budget grain: GL account, cost element, product, ...
    counterparty="supplier",         # vendor or customer
    unit="cost_centre",              # optional
    freq="Y",                        # periods derived from dates (Y, Q or M), or pass period="..."
    invoice="invoice_no", invoice_date="invoice_date", doc="document_no",
)
budget = vera.BudgetSchema(budget_line="gl_account", amount="budget", unit="cost_centre", period="year")

ledger = vera.Ledger(pd.read_csv("postings.csv"), schema,
                     budget=pd.read_csv("budget.csv"), budget_schema=budget)
result = vera.VERA().explain(ledger.scope(unit="Parks", period="2024"))
```

Without a budget table the plan is taken from the prior period (expense: prior actual × (1 + g); revenue: prior
quantity × (1 + g) at the prior average price). See [docs/custom-ledgers.md](docs/custom-ledgers.md).

The same from the command line:

```bash
vera schema --kind expense > schema.json      # edit the column names
vera scopes postings.csv --schema schema.json --budget budget.csv
vera explain postings.csv --schema schema.json --budget budget.csv --unit Parks --period 2024 \
    --llm openai:gpt-4o-mini
vera ask postings.csv --schema schema.json --budget budget.csv --unit Parks --period 2024 \
    "Which suppliers pushed Parks over budget?"
```

## LLM backends

| `llm=` | backend |
|---|---|
| `None` | template output, no LLM |
| `"llama-cpp:path/model.gguf"` | llama-cpp-python, greedy decoding, seed 0 |
| `"openai:MODEL"` | OpenAI API (`OPENAI_API_KEY`) |
| `"openai:MODEL@http://host:port/v1"` | OpenAI-compatible server (vLLM, Ollama, LM Studio, llama.cpp server) |
| `vera.CallableLLM(fn)` | any function `fn(messages, max_tokens) -> str` |

## Custom control tests

```python
def round_amounts(scope):
    cy = scope.cy
    return cy[(cy.amount >= 10_000) & (cy.amount % 1_000 == 0)][["txn_id", "amount"]]

vera.register_control("ROUND_AMOUNT", round_amounts, kinds=("expense",), label="round-amount payment")
```

A registered test is treated like the built-in ones: it can type a driver, its postings are retrieved first, and
its label appears on the evidence card. See [docs/extending.md](docs/extending.md).

## Benchmark

`vera.bench` injects drivers with known type, entity and evidence into real scopes and scores localisers:

```python
from vera.bench import build_tasks, evaluate_localiser

tasks = build_tasks(ledger.scopes(), n_tasks=100, seed=0)
evaluate_localiser(tasks, "TAVS").mean(numeric_only=True)
evaluate_localiser(tasks, "Adtributor+CT").mean(numeric_only=True)
```

`vera.baselines` contains Adtributor, top-contribution ranking, TRACE-Residual, PIPE-RAG-Ledger and
VA-NSF-Variance. See [docs/benchmark.md](docs/benchmark.md).

## Results from the paper

110 held-out tasks on the City of Pittsburgh general ledger and UCI Online Retail II, Qwen2.5-1.5B-Instruct
(Q4_K_M) on two CPU cores.

| method | VXR | DIR | FCA | Cit-hit |
|---|---:|---:|---:|---:|
| Direct prompting | 0.182 | 0.327 | 0.840 | 0.000 |
| RAG (BM25) | 0.200 | 0.391 | 0.850 | 0.136 |
| RCA + LLM | 0.255 | 0.282 | 0.911 | 0.064 |
| VA-NSF-Variance | 0.882 | 0.845 | 0.924 | 0.164 |
| VERA | 0.982 | 0.991 | 0.997 | 0.682 |

VXR: share of valid explanations; DIR: direction accuracy; FCA: field-level claim accuracy; Cit-hit: the
explanation cites a posting of the injected driver. On driver localisation, TAVS ranks the injected driver first in
56.0% of the expense-ledger tasks (best baseline 32.5%). In a stress test with 300 labelled statements the verifier
reached F1 = 0.990.

## Reproducing the paper

```bash
pip install -e ".[experiments]"
bash experiments/download_data.sh
bash experiments/download_models.sh
bash experiments/run_all.sh
```

Data sources:

- City of Pittsburgh general ledger (Checkbook Data): https://fiscalfocus.pittsburghpa.gov/d/t8t2-4b5n
- UCI Online Retail II: https://archive.ics.uci.edu/dataset/502/online+retail+ii

[experiments/README.md](experiments/README.md) maps every table and figure to the script that produces it.
[docs/reproducibility.md](docs/reproducibility.md) lists the regression checks against the original results.

## Repository layout

```
src/vera/
  api.py           VERA: analyze(), explain(), ask()
  ledger/          Scope, LedgerSchema / Ledger, affinity index, dataset presets
  attribution/     variance identities, control tests, TAVS
  evidence/        ESR, evidence cards
  explain/         prompts, claim parsing, verification, template output, questions
  llm/             llama.cpp, OpenAI-compatible and custom backends
  bench/           driver injection, perturbations, metrics, task builder
  baselines/       baselines from the paper
  cli.py           command-line interface
  data/            synthetic demo ledgers
experiments/       scripts for the paper
examples/          example scripts
docs/              documentation
tests/             test suite
```

## License

MIT. The demo ledgers in `src/vera/data/` are synthetic. UCI Online Retail II is distributed under CC BY 4.0.
