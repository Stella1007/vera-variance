"""Verified free-form generation for analysts' questions: the evidence card carries question-independent analysis
facets; the LLM reads the question and answers from the matching facet and items (verified in eval_qa.py).
usage: python run_qa_freeform.py TASKS.pkl MODEL.gguf OUT.jsonl n_pgh,n_retail"""
import sys, os, json, pickle, time, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from llama_cpp import Llama
from vera.explain.methods import prepare, build
from vera.explain.qa import INTENTS, questions, facet_prompt
from experiments.run_algo import affinity_index

tasks_p, model_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
npg, nrt = map(int, sys.argv[4].split(","))
tasks = pickle.load(open(tasks_p, "rb"))
pg = [t for t in tasks if t["task_id"].startswith("PGH")][:npg]
rt = [t for t in tasks if t["task_id"].startswith("RETAIL")][:nrt]
del tasks
sel = [x for pair in itertools.zip_longest(pg, rt) for x in pair if x is not None]
done = set()
if os.path.exists(out_p):
    for l in open(out_p):
        r = json.loads(l); done.add((r["task_id"], r["intent"]))
llm = Llama(model_path=model_p, n_ctx=4096, n_threads=int(os.environ.get("NTHREADS", "2")), verbose=False, seed=0)
vh = affinity_index()
f = open(out_p, "a")
for ti, t in enumerate(sel):
    todo = [(ii, it) for ii, it in enumerate(INTENTS) if (t["task_id"], it) not in done]
    if not todo:
        continue
    P = prepare(t, vh, None)
    msgs, meta = build("VERA", P)
    for ii, it in todo:
        variant = (ti + ii) % 3                      # same question as run_qa.py
        q = questions(P["scope"])[it][variant]
        t0 = time.time()
        r2 = llm.create_chat_completion(messages=facet_prompt(msgs, meta, q, P["scope"].kind), max_tokens=200,
                                        temperature=0.0, seed=0)
        rec = dict(task_id=t["task_id"], dataset=P["scope"].dataset, type=t["gold"]["type"], intent=it, variant=variant,
                   question=q, raw=r2["choices"][0]["message"]["content"], gen_sec=time.time() - t0,
                   prompt_tokens=r2["usage"]["prompt_tokens"], completion_tokens=r2["usage"]["completion_tokens"])
        f.write(json.dumps(rec) + "\n"); f.flush()
    print(t["task_id"], flush=True)
