# Changelog

## 1.0.0 (2026-12-25)

First public release.

- `vera.VERA` engine with `analyze()`, `explain()` and `ask()`; result objects with Markdown and JSON export.
- Generic ledger loading: `LedgerSchema`, `BudgetSchema`, `Ledger` (units, periods, prior-period pairing,
  plans derived from the prior period, cross-unit affinity index).
- Expense and revenue ledgers handled by ledger kind; presets for the City of Pittsburgh general ledger and UCI
  Online Retail II.
- LLM backends: llama.cpp (GGUF), any OpenAI-compatible server, custom callables, scripted replay.
- Custom control tests (`register_control`) that become driver types.
- `vera` command line: `demo`, `schema`, `scopes`, `analyze`, `explain`, `ask`.
- `vera.bench`: VarBench task builder for any ledger, localiser evaluation, perturbations, metrics.
- Baselines: Adtributor, top-contribution, TRACE-Residual, PIPE-RAG-Ledger, VA-NSF-Variance.
- `experiments/`: scripts that reproduce every table and figure of the paper; regression-checked against the
  original results.
- Synthetic demo ledgers, examples, documentation and a 66-test suite.
