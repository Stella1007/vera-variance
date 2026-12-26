"""Post-hoc (re)evaluation of LLM outputs with all metrics.
usage: python eval_e2e.py RESULTS.jsonl OUT.csv [TASKS.pkl]"""
import sys, os, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.explain.methods import prepare, build, postprocess, VERIFIED
from vera.bench.metrics import explain_metrics, global_values, entity_values, enf_score, csr_score
from vera.explain.claims import truth_fields, fca_counts, typed_numbers
from vera.explain.verify import first_cue, name_patterns, mask_names
from experiments.run_algo import affinity_index

res = pd.read_json(sys.argv[1], lines=True)
tp = sys.argv[3] if len(sys.argv) > 3 else f"{RESULTS}/tasks_main.pkl"
want = set(res.task_id)
tasks = {t["task_id"]: t for t in pickle.load(open(tp, "rb")) if t["task_id"] in want}
vh = affinity_index()
rows = []
STATS = ("num_ok", "num_cite_fix", "field_fix", "num_snap", "sent_drop", "dir_fix", "cov_add", "tag_add", "total_add",
         "ent_add", "entity_fix", "final_drop", "rounds", "n_claims", "n_kept", "abstain", "viol_first", "viol_last", "parse_fail", "fixed_point")
for tid, g in res.groupby("task_id", sort=False):
    t = tasks[tid]
    P = prepare(t, vh, None)
    extra, cards, fcards = [], [], []      # aggregates computed by the deterministic analysis
    for mm in ("VERA", "VERA-noRules"):
        _, mt = build(mm, P)
        extra += [v for vs in mt["card_vals"].values() for v in vs]
        cards += [(d["values"], mt["card_vals"][f"E{j}"]) for j, d in enumerate(mt["drivers"], 1)]
        fcards += [(d["values"], mt["card_f"][f"E{j}"]) for j, d in enumerate(mt["drivers"], 1)]
    VS = global_values(P["scope"], P["L"], P["T"], extra)
    NP = name_patterns(None, P["ids"])
    EV = entity_values(P["scope"], P["L"], P["T"], cards)
    TR = truth_fields(P["scope"], P["L"], P["T"], fcards)
    for r in g.itertuples():
        gen_m = "VERA" if r.method in ("VERA-noRepair",) else r.method
        _, meta = build(gen_m, P)
        final, info = (r.final if isinstance(r.final, str) else ""), {}
        if r.method in VERIFIED or r.method == "VERA-noPointer":
            final, info = postprocess(r.method, r.raw, meta, P)      # current verifier on the stored raw draft
        met = explain_metrics(final, P["scope"], P["T"], t["gold"], meta["idmap"], VS, P["ids"])
        fm = mask_names(final, NP)              # digits inside entity names are not numeric claims (all methods)
        mm = explain_metrics(fm, P["scope"], P["T"], t["gold"], meta["idmap"], VS, P["ids"])
        met.update({k: mm[k] for k in ("nfr", "n_nums", "n_unsup", "tva")})
        met["enf"] = enf_score(fm, EV, VS, P["ids"])
        ck = {}
        for tg, tid_ in (meta.get("idmap") or {}).items():
            src = P["scope"].cy if (P["scope"].cy.txn_id == tid_).any() else P["scope"].py
            row = src[src.txn_id == tid_].iloc[0]
            ck[tg] = [(dd, row[dd]) for dd in P["scope"].dims]
        for j, dv in enumerate(meta.get("drivers") or [], 1):
            ck[f"E{j}"] = list(dv["values"].items())
        ok, tot = fca_counts(fm, TR, P["ids"], P["scope"].name, ck)
        met["fca"] = ok / tot if tot else np.nan
        met["fca_n"] = tot
        csr, dang, ncit = csr_score(final, P["scope"], meta["idmap"], P["ids"], meta)
        met.update(csr=csr, dangling=dang, n_cit=ncit)
        empty = not final.strip()
        if empty:                                   # abstention counts as failure
            met.update(nfr=0.0, enf=0.0, fca=0.0)
        cue = first_cue(final, P["scope"].kind)[0]
        wrong_dir = cue != 0 and cue != int(np.sign(P["T"]["V"]))
        met["vxr"] = float((not empty) and (met["n_unsup"] == 0) and (tot == 0 or ok == tot) and not wrong_dir
                           and dang == 0)
        met["typed_share"] = (tot / met["n_nums"]) if met["n_nums"] else np.nan
        base = {k: getattr(r, k) for k in ("task_id", "dataset", "type", "method", "model", "gen_sec",
                                            "prompt_tokens", "completion_tokens")}
        for k in STATS:
            base[k] = info.get(k, getattr(r, k, np.nan))
        base["final"] = final
        rows.append({**base, **met})
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False)
cols = ["nfr", "enf", "fca", "vxr", "tva", "dir", "dh", "typ", "csr", "cit_hit", "cit_ver", "trace", "n_words"]
print(out.groupby("method")[cols].mean().round(3).to_string())
