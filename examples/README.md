# Examples

| script | shows |
|---|---|
| `01_quickstart.py` | analysis, evidence card, explanation and questions on the synthetic city ledger |
| `02_custom_ledger.py` | mapping your own posting and budget tables; a report for every scope; JSON/Markdown export |
| `03_llm_backends.py` | llama.cpp, OpenAI, OpenAI-compatible servers and a custom function; what the verifier repairs |
| `04_custom_control_test.py` | registering a custom control test that becomes a driver type |
| `05_revenue_ledger.py` | a sales ledger without a budget table (plan derived from last year) |
| `06_benchmark.py` | building VarBench tasks and comparing localisers, including your own |
| `07_pittsburgh.py` | the paper's real expenditure ledger through the dataset preset |

`schemas/` holds JSON schema files for the CLI (`vera scopes postings.csv --schema schemas/demo_expense.json ...`),
and `data/make_demo_data.py` regenerates the synthetic demo ledgers.

Run from the repository root, e.g. `python examples/01_quickstart.py`.
