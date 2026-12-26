"""Intent-guided rendering, step 1: the LLM maps each analyst question to one of five intents; eval_qa.py renders
the matching analysis facet. Same questions as run_qa_freeform.py.
usage: python run_qa_intent.py TASKS.pkl MODEL.gguf OUT.jsonl n_pgh,n_retail"""
import sys, os, json, pickle, time, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from llama_cpp import Llama
from vera.explain.qa import INTENTS, questions, intent_messages, parse_intent

tasks_p, model_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
npg, nrt = map(int, sys.argv[4].split(","))
tasks = pickle.load(open(tasks_p, "rb"))
pg = [t for t in tasks if t["task_id"].startswith("PGH")][:npg]
rt = [t for t in tasks if t["task_id"].startswith("RETAIL")][:nrt]
sel = [x for pair in itertools.zip_longest(pg, rt) for x in pair if x is not None]
llm = Llama(model_path=model_p, n_ctx=2048, n_threads=int(os.environ.get("NTHREADS", "2")), verbose=False, seed=0)
f = open(out_p, "w")
for ti, t in enumerate(sel):
    for ii, it in enumerate(INTENTS):
        variant = (ti + ii) % 3
        q = questions(t["scope"])[it][variant]
        t0 = time.time()
        r = llm.create_chat_completion(messages=intent_messages(q), max_tokens=8, temperature=0.0, seed=0)
        raw = r["choices"][0]["message"]["content"]
        f.write(json.dumps(dict(task_id=t["task_id"], intent=it, variant=variant, question=q, raw=raw,
                                pred=parse_intent(raw), sec=time.time() - t0)) + "\n"); f.flush()
