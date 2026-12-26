#!/usr/bin/env bash
# Reproduce every result in the paper, in order. Run from the repository root after
#   pip install -e ".[experiments]" && bash experiments/download_data.sh && bash experiments/download_models.sh
# Steps 1-4 need no LLM. Steps 5-7 run the LLMs on the CPU and take most of the time (a VERA explanation takes a
# median of 42 s with the 1.5B model on two cores; the 7B model is several times slower). Every LLM script appends
# to its output file and skips finished (task, method) pairs, so an interrupted run can be restarted.
set -euo pipefail
export VERA_RESULTS="${VERA_RESULTS:-$(pwd)/results}" VERA_CACHE="${VERA_CACHE:-$(pwd)/cache}"
R="$VERA_RESULTS"; C="$VERA_CACHE"; M="${VERA_MODELS:-$(pwd)/models}"
mkdir -p "$R"/{test,disjoint,real_scopes,qa,stress} "$C"
py() { echo "+ python $*"; python "$@"; }

# 1  VarBench (Section 5.2) and dataset statistics (Table 1)
py experiments/build_tasks.py 200 "$R/tasks_main.pkl" 0.7 1.5 0        # development split, seed 0 (400 tasks)
py experiments/build_tasks.py 200 "$R/tasks_test.pkl" 0.7 1.5 1        # held-out test split, seed 1 (400 tasks)
py experiments/build_disjoint.py 100 "$R/tasks_disjoint.pkl" 2          # scope-disjoint split, seed 2 (200 tasks)
py experiments/build_natural.py "$R/tasks_natural.pkl" 15               # 30 real scopes without injected drivers
py experiments/export_manifest.py                                       # results/varbench_manifest.csv
py experiments/data_stats.py                                            # results/data_stats.json

# 2  TRACE-Residual models (cross-fitted LightGBM, fitted on un-injected scopes)
py experiments/train_trace.py "$C/trace.pkl"

# 3  Driver localisation and evidence retrieval (Tables 2, 3; Supplementary Tables S2, S3 and Fig. S1)
py experiments/run_algo.py "$R/tasks_test.pkl" "$R/test/algo_test.csv"
py experiments/algo_stats.py "$R/test/algo_test.csv" "$R/tasks_test.pkl" "$R/test/algo_stats.csv"

# 4  Robustness and generalisation (Section 6.6, Fig. 2; Supplementary Tables S1, S5, S6 and Fig. S2)
py experiments/run_algo.py "$R/tasks_disjoint.pkl" "$R/disjoint/algo_disjoint.csv" '{"ks": [10]}'   # evidence budget k = 10 only
py experiments/algo_stats.py "$R/disjoint/algo_disjoint.csv" "$R/tasks_disjoint.pkl" "$R/disjoint/algo_stats.csv"
py experiments/run_extra.py robust "$R/test/robust_test.csv" 100 "$R/tasks_test.pkl"   # ledger perturbations
py experiments/run_extra.py alloc  "$R/test/alloc_test.csv" 100 "$R/tasks_test.pkl"    # budget-allocation rules
py experiments/run_extra.py sens   "$R/test/sens_dev.csv"   100 "$R/tasks_main.pkl"    # sensitivity (dev split)
py experiments/run_extra.py snr    "$R/test/snr.csv" 60                                # injected magnitude
py experiments/run_hard.py "$R/test/hard" 100                                          # two drivers; un-injected scopes

# 5  End-to-end explanation (Table 4, ablation Table 7, case study Table 8, backbone comparison)
E2E="Direct,RAG-BM25,RCA-LLM,VA-NSF,VERA-Template,VERA,VERA-noRepair"
py experiments/run_e2e.py "$R/tasks_test.pkl" "$M/qwen1.5b.gguf" "$R/test/e2e_qwen1.5b.jsonl" "$E2E" 60,50
py experiments/run_e2e.py "$R/tasks_test.pkl" "$M/qwen1.5b.gguf" "$R/test/e2e_qwen1.5b.jsonl" VERA-noPointer,VERA-noRules,VERA-PIPE 12,10
py experiments/run_e2e.py "$R/tasks_test.pkl" "$M/qwen0.5b.gguf" "$R/test/e2e_qwen0.5b.jsonl" Direct,RCA-LLM,VERA,VERA-noRepair 6,5
py experiments/run_e2e.py "$R/tasks_test.pkl" "$M/qwen7b.gguf"   "$R/test/e2e_qwen7b.jsonl"   Direct,VERA,VERA-noRepair 6,5
for m in qwen1.5b qwen0.5b qwen7b; do
  py experiments/eval_e2e.py "$R/test/e2e_$m.jsonl" "$R/test/e2e_eval_$m.csv" "$R/tasks_test.pkl"
done
py experiments/e2e_stats.py "$R/test/e2e_eval_qwen1.5b.csv" "$R/tasks_test.pkl" "$R/test/e2e_stats.csv"
#    scope-disjoint tasks (lower panel of Table 4) and real scopes (Section 6.6)
py experiments/run_e2e.py "$R/tasks_disjoint.pkl" "$M/qwen1.5b.gguf" "$R/disjoint/e2e_disjoint.jsonl" Direct,RCA-LLM,VERA-Template,VERA,VERA-noRepair 30,25
py experiments/eval_e2e.py "$R/disjoint/e2e_disjoint.jsonl" "$R/disjoint/e2e_eval_disjoint.csv" "$R/tasks_disjoint.pkl"
py experiments/run_e2e.py "$R/tasks_natural.pkl" "$M/qwen1.5b.gguf" "$R/real_scopes/e2e_natural.jsonl" Direct,VERA-Template,VERA 15,15
py experiments/eval_e2e.py "$R/real_scopes/e2e_natural.jsonl" "$R/real_scopes/e2e_eval_natural.csv" "$R/tasks_natural.pkl"

# 6  Verifier stress test (Table 5)
py experiments/stress_test.py "$R/tasks_test.pkl" "$R/stress/stress_test.csv" 50 8

# 7  Question-adaptive explanation (Table 6, Supplementary Table S4): 22 tasks x 5 intents
py experiments/run_qa_intent.py   "$R/tasks_test.pkl" "$M/qwen7b.gguf"   "$R/qa/route_qwen7b.jsonl"   12,10
py experiments/run_qa_intent.py   "$R/tasks_test.pkl" "$M/qwen1.5b.gguf" "$R/qa/route_qwen1.5b.jsonl" 12,10
py experiments/run_qa_freeform.py "$R/tasks_test.pkl" "$M/qwen7b.gguf"   "$R/qa/qa_freeform_qwen7b.jsonl"   12,10
py experiments/run_qa_freeform.py "$R/tasks_test.pkl" "$M/qwen1.5b.gguf" "$R/qa/qa_freeform_qwen1.5b.jsonl" 12,10
py experiments/eval_qa.py "$R/qa/qa_freeform_qwen1.5b.jsonl" "$R/qa/qa_eval.csv" "$R/tasks_test.pkl" \
   "$R/qa/route_qwen1.5b.jsonl:Route 1.5B" "$R/qa/route_qwen7b.jsonl:Route 7B"
py experiments/eval_qa.py "$R/qa/qa_freeform_qwen7b.jsonl" "$R/qa/qa_eval_7b.csv" "$R/tasks_test.pkl"

# 8  Run time, tables and figures
py experiments/timing.py                 # results/test/timing_test.json (Section 6.7)
py experiments/make_tables.py            # results/tables/*.json (every table of the paper and the supplement)
py experiments/make_figures.py           # results/figs/fig_robust.png, fig_sens.png, fig_snr.png, fig_ev_k.png
py experiments/fig_arch.py               # results/figs/fig_arch.png (Fig. 1)
