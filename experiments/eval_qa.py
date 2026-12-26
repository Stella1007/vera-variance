"""Score question-adaptive answers (Table 6 and Supplementary Table S4).
usage: python eval_qa.py QA_FREEFORM.jsonl OUT.csv TASKS.pkl [INTENTS.jsonl:LABEL ...]

QA_FREEFORM.jsonl comes from run_qa_freeform.py and gives "VERA" (verified free-form generation) and
"VERA (unverified)". Each INTENTS.jsonl:LABEL pair (from run_qa_intent.py) adds intent-guided rendering under LABEL.
The templates given the true intent, routed by keywords and without adaptation are scored as references."""
import sys, os, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.explain.methods import prepare, build
from vera.explain.verify import verify_repair, first_cue, norm_tags, name_patterns, mask_names
from vera.bench.metrics import explain_metrics, global_values
from vera.explain.claims import truth_fields, fca_counts
from vera.attribution.controls import rule_flags
from vera.explain.qa import template_answer, route, qa_score
from experiments.run_algo import affinity_index

fac = pd.read_json(sys.argv[1], lines=True)
routes = {}                                    # label -> {(task, intent): predicted intent}
for arg in sys.argv[4:]:
    path, lab = arg.split(":", 1)
    rr = pd.read_json(path, lines=True)
    routes[lab] = {(a, b): c for a, b, c in rr[["task_id", "intent", "pred"]].values}
want = set(fac.task_id)
tasks = {t["task_id"]: t for t in pickle.load(open(sys.argv[3], "rb")) if t["task_id"] in want}
vh = affinity_index()
rows = []
for tid, g in fac.groupby("task_id", sort=False):
    t = tasks[tid]
    P = prepare(t, vh, None)
    s = P["scope"]
    _, meta = build("VERA", P)
    VS = global_values(s, P["L"], P["T"], [v for vs in meta["card_vals"].values() for v in vs])
    TR = truth_fields(s, P["L"], P["T"], [(d["values"], meta["card_f"][f"E{j}"]) for j, d in enumerate(meta["drivers"], 1)])
    fl = rule_flags(s, vh)
    natural_dup = bool((fl.rule == "DUPLICATE").any()) if len(fl) else False
    ck = {f"E{j}": list(d["values"].items()) for j, d in enumerate(meta["drivers"], 1)}
    NP = name_patterns(None, P["ids"])
    ver = lambda raw: verify_repair(raw, s, P["T"], meta["drivers"], meta["card_vals"], meta["ev_driver"], P["ids"],
                                    meta["entity_names"], mode="full", entity_display=meta["entity_display"],
                                    card_f=meta["card_f"], complete=False)
    tpl = lambda it: template_answer(it, P, meta["drivers"], meta["ev_driver"], meta["entity_display"])
    for r in g.itertuples():
        outs = {"VERA": ver(r.raw)[0], "VERA (unverified)": norm_tags(r.raw),
                "QTemplate (keyword routing)": tpl(route(r.question)), "QTemplate (oracle intent)": tpl(r.intent),
                "Template (non-adaptive)": tpl("overall")}
        for lab, rt in routes.items():
            if (tid, r.intent) in rt:
                outs[lab] = tpl(rt[(tid, r.intent)])
        for m, txt in outs.items():
            met = explain_metrics(txt, s, P["T"], t["gold"], meta["idmap"], VS, P["ids"])
            tm = mask_names(txt, NP)
            met.update({k: v for k, v in explain_metrics(tm, s, P["T"], t["gold"], meta["idmap"], VS, P["ids"]).items()
                        if k in ("nfr", "n_nums", "n_unsup")})
            ok, tot = fca_counts(tm, TR, P["ids"], s.name, ck)
            cue = first_cue(txt, s.kind)[0]
            vxr = float(bool(txt.strip()) and met["n_unsup"] == 0 and (tot == 0 or ok == tot))
            rows.append(dict(task_id=tid, dataset=s.dataset, type=t["gold"]["type"], intent=r.intent, variant=r.variant,
                             question=r.question, method=m, routed_ok=route(r.question) == r.intent,
                             score=qa_score(r.intent, txt, P, t["gold"], met, natural_dup), vxr=vxr,
                             fca=ok / tot if tot else np.nan, nfr=met["nfr"], n_words=len(txt.split()), text=txt))
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False)
pd.set_option("display.width", 200)
print(out.pivot_table(index="method", columns="intent", values="score", aggfunc="mean").round(3).to_string())
print(out.assign(para=out.variant > 0).pivot_table(index="method", columns="para", values="score", aggfunc="mean").round(3))
print(out.groupby("method")[["score", "vxr", "fca", "nfr", "n_words"]].mean().round(3))
print("router accuracy by variant:", out[out.method == "VERA"].groupby("variant").routed_ok.mean().round(3).to_dict())
for lab, rt in routes.items():
    v = out[out.method == "VERA"]
    acc = [(rt.get((a, b)) == b) for a, b in v[["task_id", "intent"]].values if (a, b) in rt]
    print(lab, "intent accuracy:", round(float(np.mean(acc)), 3) if acc else None)
