# Reproducing the paper

These scripts reproduce every table and figure of *Evidence-Grounded Large Language Models for Explainable
Financial Variance Analysis* from two public ledgers.

```bash
pip install -e ".[experiments]"
bash experiments/download_data.sh        # -> data/pgh/..., data/retail/...
bash experiments/download_models.sh      # -> models/qwen{0.5b,1.5b,7b}.gguf
bash experiments/run_all.sh              # -> results/
```

`run_all.sh` lists every command with its arguments. The steps without an LLM (benchmark, localisation, retrieval,
robustness) are fast; the LLM steps take most of the time on a CPU (a VERA explanation takes a median of 42 s with
the 1.5B model on two cores). LLM scripts append to their output and skip finished (task, method) pairs, so they can
be interrupted and restarted. Folders can be moved with `VERA_DATA`, `VERA_MODELS`, `VERA_RESULTS`, `VERA_CACHE`;
`NTHREADS` sets the llama.cpp threads.

## Data

| dataset | page | download |
|---|---|---|
| City of Pittsburgh general ledger ("Checkbook Data", Socrata resource `t8t2-4b5n`), FY2021–2024, ledger types AA (actual) and B4 (adopted budget) | https://fiscalfocus.pittsburghpa.gov/d/t8t2-4b5n | https://fiscalfocus.pittsburghpa.gov/resource/t8t2-4b5n.json (`download_pgh.py` pages through it) |
| UCI Online Retail II (id 502, DOI 10.24432/C5CG6D, CC BY 4.0) | https://archive.ics.uci.edu/dataset/502/online+retail+ii | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip |

The Pittsburgh portal is refreshed nightly, so a new download can differ slightly from the snapshot used in the
paper (11 December 2026).

## Models

| file | model | download |
|---|---|---|
| `qwen1.5b.gguf` | Qwen2.5-1.5B-Instruct Q4_K_M (main backbone) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF |
| `qwen7b.gguf` | Qwen2.5-7B-Instruct Q4_K_M (follow-up questions) | https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF |
| `qwen0.5b.gguf` | Qwen2.5-0.5B-Instruct Q4_K_M (backbone comparison) | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF |

## Paper item → script → output

| paper item | script(s) | output |
|---|---|---|
| Table 1 | `data_stats.py` | `results/data_stats.json` |
| VarBench splits (dev seed 0, test seed 1, scope-disjoint seed 2, 30 real scopes) | `build_tasks.py`, `build_disjoint.py`, `build_natural.py`, `export_manifest.py` | `results/tasks_*.pkl`, `results/varbench_manifest.csv` |
| Tables 2, 3; Tables S2, S3; Fig. S1 | `train_trace.py`, `run_algo.py`, `algo_stats.py` | `results/test/algo_test.csv`, `algo_stats.csv` |
| Table 4 (held-out), Table 7 (ablation), Table 8 (case) | `run_e2e.py`, `eval_e2e.py`, `e2e_stats.py` | `results/test/e2e_qwen1.5b.jsonl`, `e2e_eval_qwen1.5b.csv`, `e2e_stats.csv` |
| Table 4 (scope-disjoint), Table S6 | `run_algo.py`, `run_e2e.py`, `eval_e2e.py` | `results/disjoint/` |
| Table 5 (verifier stress test) | `stress_test.py` | `results/stress/stress_test.csv` |
| Table 6, Table S4 (questions) | `run_qa_intent.py`, `run_qa_freeform.py`, `eval_qa.py` | `results/qa/` |
| Fig. 2, Tables S1, S5, Fig. S2 | `run_extra.py robust / sens / alloc / snr` | `results/test/robust_test.csv`, `sens_dev.csv`, `alloc_test.csv`, `snr.csv` |
| Two drivers; un-injected scopes; real-scope explanations | `run_hard.py`, `run_e2e.py`, `eval_e2e.py` | `results/test/hard_*.csv`, `results/real_scopes/` |
| Backbone comparison | `run_e2e.py`, `eval_e2e.py` | `results/test/e2e_eval_qwen0.5b.csv`, `e2e_eval_qwen7b.csv` |
| Run time | `timing.py` | `results/test/timing_test.json` |
| All tables and figures | `make_tables.py`, `make_figures.py`, `fig_arch.py` | `results/tables/*.json`, `results/figs/*.png` |

## Method names in the result files

| paper | `method` value |
|---|---|
| TopContrib (+CT), Adtributor (+CT) | `TopContrib`, `TopContrib+CT`, `Adtributor`, `Adtributor+CT` |
| TRACE-Residual (+CT) | `TRACE`, `TRACE+CT` |
| TAVS and ablations | `TAVS`, `TAVS-noRules`, `TAVS-noTypes`, `TAVS-noRefine` |
| ESR, ESR-min, retrieval baselines | `ESR`, `ESR-min`, `PIPE-RAG-Ledger`, `Cond-TopAmount`, `Cond-BM25`, `TopAmount`, `BM25` |
| VA-NSF-Variance | `VA-NSF` |
| VERA w/o verification / w/o pointers / w/o rule layer | `VERA-noRepair` / `VERA-noPointer` / `VERA-noRules` |
| ESR → PIPE-RAG-Ledger evidence | `VERA-PIPE` |
| Intent-guided rendering (7B / 1.5B) | `Route 7B` / `Route 1.5B` |
| Verified free-form generation | `VERA` in `results/qa/qa_eval*.csv` (unverified: `VERA (unverified)`) |
| Templates: true intent / keyword-routed / non-adaptive | `QTemplate (oracle intent)` / `QTemplate (keyword routing)` / `Template (non-adaptive)` |
