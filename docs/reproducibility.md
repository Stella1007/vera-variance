# Reproducing the paper

Everything needed is in [`experiments/`](../experiments); its README maps each table and figure to the script and
output file that produce it.

## Data

| dataset | page | direct download |
|---|---|---|
| City of Pittsburgh general ledger ("Checkbook Data", Socrata `t8t2-4b5n`) | https://fiscalfocus.pittsburghpa.gov/d/t8t2-4b5n | API: https://fiscalfocus.pittsburghpa.gov/resource/t8t2-4b5n.json |
| UCI Online Retail II (id 502, DOI 10.24432/C5CG6D, CC BY 4.0) | https://archive.ics.uci.edu/dataset/502/online+retail+ii | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip |

The Pittsburgh portal is refreshed nightly; the paper uses the snapshot downloaded on 11 December 2026.

## Models

Qwen2.5-0.5B/1.5B/7B-Instruct in Q4_K_M GGUF, see [llm-backends.md](llm-backends.md#models-used-in-the-paper).

## Determinism

- VarBench splits use seeds 0 (development), 1 (held-out test) and 2 (scope-disjoint); real scopes use seed 31; the
  verifier stress test uses seed 8.
- LLM decoding is greedy with seed 0 on llama.cpp.
- All metrics are computed deterministically from the text and the ledger; no LLM is used as a judge.

## Regression against the original results

The package was refactored from the research code without changing any algorithm, and the refactored code was run
again end to end against the original results:

| check | rows compared | result |
|---|---:|---|
| VarBench rebuilt from the raw ledgers (held-out test, scope-disjoint, real scopes) | 630 tasks | identical postings, budgets, gold records and questions |
| TRACE-Residual retrained; localisation and retrieval on the held-out test split | 16,000 | identical |
| localisation and retrieval on the scope-disjoint split | 4,000 | identical |
| stored LLM drafts re-verified and re-scored (held-out test, all methods) | 836 | identical explanations and metrics |
| the same for the scope-disjoint tasks and the real scopes | 275 + 90 | identical |
| verifier stress test (seed 8) | 300 | identical |
| question answering, 7B model (all intents and methods) | 550 | identical answers and scores |
| all tables of the paper and the supplement rebuilt from the results | 19 tables | identical |
