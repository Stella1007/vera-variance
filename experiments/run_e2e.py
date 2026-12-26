"""End-to-end LLM evaluation.
usage: python run_e2e.py TASKS.pkl MODEL.gguf OUT.jsonl METHODS(comma) [n_pgh,n_retail] [k]"""
import sys, os, json, pickle, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from llama_cpp import Llama
from vera.explain.methods import prepare, build, postprocess
from vera.bench.metrics import explain_metrics, global_values
from vera.evidence.retrieval import Dense
from vera.explain.template import render_template
from vera.baselines.va_nsf import Card, run_vansf
from experiments.run_algo import affinity_index

tasks_p, model_p, out_p, methods = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
npg, nrt = (list(map(int, sys.argv[5].split(","))) * 2)[:2] if len(sys.argv) > 5 else (10 ** 6, 10 ** 6)
K = int(sys.argv[6]) if len(sys.argv) > 6 else 10
tasks = pickle.load(open(tasks_p, "rb"))
pg = [t for t in tasks if t["task_id"].startswith("PGH")][:npg]
rt = [t for t in tasks if t["task_id"].startswith("RETAIL")][:nrt]
del tasks
sel = [x for pair in itertools.zip_longest(pg, rt) for x in pair if x is not None]   # interleave the ledgers
done = set()
if os.path.exists(out_p):
    for l in open(out_p):
        r = json.loads(l); done.add((r["task_id"], r["method"]))
mname = os.path.basename(model_p).replace(".gguf", "")
llm = Llama(model_path=model_p, n_ctx=4096, n_threads=int(os.environ.get("NTHREADS", "2")), verbose=False, seed=0)
cache_p = f"{CACHE}/dense.pkl"
dense = Dense(pickle.load(open(cache_p, "rb")) if os.path.exists(cache_p) else {}) if "RAG-Dense" in methods else None
vh = affinity_index()
f = open(out_p, "a")
t_start = time.time()
for t in sel:
    todo = [m for m in methods if (t["task_id"], m) not in done]
    if not todo:
        continue
    P = prepare(t, vh, dense, k=K)
    VS = global_values(P["scope"], P["L"], P["T"])
    raw_cache = {}
    for m in todo:
        gen_m = "VERA" if m == "VERA-noRepair" else m
        msgs, meta = build(gen_m, P)
        t0 = time.time()
        info = {}
        if m == "VERA-Template":
            raw = render_template(P, meta["drivers"], meta["ev_driver"], meta["entity_display"])
            usage, dt = {"prompt_tokens": 0, "completion_tokens": 0}, time.time() - t0
            final = raw
        elif m == "VA-NSF":
            card = Card(P, meta["drivers"], meta["card_f"], meta["ev_driver"], meta["entity_display"])
            final, info = run_vansf(llm, msgs, card)
            raw = info.pop("raw")
            usage = {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"]}
            dt = time.time() - t0
        else:
            if gen_m in raw_cache:
                raw, usage, dt = raw_cache[gen_m]
            else:
                r = llm.create_chat_completion(messages=msgs, max_tokens=300 if m == "PAL" else 200, temperature=0.0, seed=0)
                raw, usage, dt = r["choices"][0]["message"]["content"], r["usage"], time.time() - t0
                raw_cache[gen_m] = (raw, usage, dt)
            final, info = postprocess(m, raw, meta, P)
        met = explain_metrics(final, P["scope"], P["T"], t["gold"], meta["idmap"], VS, P["ids"])
        rec = dict(task_id=t["task_id"], dataset=P["scope"].dataset, type=t["gold"]["type"], method=m, model=mname,
                   raw=raw, final=final, prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                   gen_sec=dt, **{k: v for k, v in info.items() if k not in ("prompt_tokens", "completion_tokens", "gen_sec")},
                   **met)
        f.write(json.dumps(rec, default=float) + "\n"); f.flush()
    print(t["task_id"], f"{time.time()-t_start:.0f}s", flush=True)
