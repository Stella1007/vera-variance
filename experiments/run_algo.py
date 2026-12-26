"""Localisation / typing / evidence-retrieval evaluation (no LLM).
usage: python run_algo.py TASKS.pkl OUT.csv [config-json]"""
import sys, json, pickle, time, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.attribution.identities import build_leaves
from vera.attribution.controls import rule_flags
from vera.attribution.tavs import tavs, common_typing
from vera.baselines.localisation import adtributor, top_contribution
from vera.evidence.retrieval import bm25_retrieve, Dense, topamount_retrieve, rca_topamount, esr, conditioned
from vera.bench.metrics import loc_metrics, ev_metrics
from vera.ledger.presets import load_pgh, pgh_affinity



def run(tasks, cfg, dense=None, vendor_home=None, trace=None):
    rows = []
    K = cfg.get("K", 5); ks = cfg.get("ks", [5, 10, 20])
    for t in tasks:
        s, gold = t["scope"], t["gold"]
        L = build_leaves(s)
        flags = rule_flags(s, vendor_home)
        base = dict(task_id=t["task_id"], dataset=s.dataset, type=gold["type"], m=gold["m"])
        loc = {
            "TAVS": tavs(s, L, flags, K=K, theta=cfg.get("theta", 0.5), w2=cfg.get("w2", 0.85),
                         w_rule=cfg.get("w_rule", 1.0), eps=cfg.get("eps", 0.03), rule_cap=cfg.get("rule_cap", "grain")),
            "TAVS-noRules": tavs(s, L, None, K=K, use_rules=False),
            "TAVS-noTypes": tavs(s, L, flags, K=K, use_types=False),
            "TAVS-noRefine": tavs(s, L, flags, K=K, refine=False),
            "Adtributor": adtributor(s, L, K=K),
            "TopContrib": top_contribution(s, L, K=K),
        }
        if trace is not None:
            loc["TRACE"] = trace[s.dataset].rank(s, L, K=K)
        if cfg.get("loc_only_main"):
            loc = {k: v for k, v in loc.items() if k in ("TAVS", "Adtributor", "TopContrib", "TRACE")}
        if cfg.get("common_typing", True):
            for b in ("Adtributor", "TopContrib", "TRACE"):
                if b in loc:
                    loc[b + "+CT"] = common_typing(s, L, flags, loc[b])
        for name, drv in loc.items():
            rows.append({**base, "kind": "loc", "method": name, **loc_metrics(drv, gold)})
        if cfg.get("skip_ev"):
            continue
        for k in ks:
            ev = {
                "BM25": bm25_retrieve(s, s.question, k),
                "TopAmount": topamount_retrieve(s, k),
                "Adtributor+TopAmount": rca_topamount(s, loc["Adtributor"], k),
                "ESR": esr(s, L, loc["TAVS"], k=k, rho=cfg.get("rho", 0.8), fill=True),
                "ESR-min": esr(s, L, loc["TAVS"], k=k, rho=cfg.get("rho", 0.8)),
            }
            if cfg.get("conditioned", True):
                ev["PIPE-RAG-Ledger"] = conditioned(s, L, loc["TAVS"], k=k, ranker="pipe", flags=flags)
                ev["Cond-TopAmount"] = conditioned(s, L, loc["TAVS"], k=k, ranker="topamount")
                ev["Cond-BM25"] = conditioned(s, L, loc["TAVS"], k=k, ranker="bm25")
            if "TAVS-noTypes" in loc:
                ev["ESR-untyped"] = esr(s, L, loc["TAVS-noTypes"], k=k, typed=False, fill=True)
                ev["ESR-noRules"] = esr(s, L, loc["TAVS-noRules"], k=k, fill=True)
            if dense is not None:
                ev["Dense"] = dense.retrieve(s, s.question, k)
            for name, r in ev.items():
                rows.append({**base, "kind": "ev", "method": name, "k": k, **ev_metrics(r, gold)})
    return pd.DataFrame(rows)


def affinity_index():
    """Vendor-cost-centre affinity of the Pittsburgh ledger (misposting control test)."""
    pgh = load_pgh(f"{DATA}/pgh/pgh_gl_2021_2024.parquet")
    return pgh_affinity(pgh)


if __name__ == "__main__":
    tasks = pickle.load(open(sys.argv[1], "rb"))
    cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    vh = affinity_index()
    trace = pickle.load(open(f"{CACHE}/trace.pkl", "rb")) if cfg.get("trace", True) else None
    dense = None
    if cfg.get("dense", False):
        import os
        cache_p = f"{CACHE}/dense.pkl"
        cache = pickle.load(open(cache_p, "rb")) if os.path.exists(cache_p) else {}
        dense = Dense(cache)
    t0 = time.time()
    df = run(tasks, cfg, dense, vh, trace)
    if dense is not None:
        pickle.dump(dense.cache, open(f"{CACHE}/dense.pkl", "wb"))
    df.to_csv(sys.argv[2], index=False)
    print(f"{time.time()-t0:.0f}s")
    print(df[df.kind == "loc"].groupby(["dataset", "method"])[["hit@1", "hit@3", "mrr", "type_acc"]].mean().round(3))
    print(df[df.kind == "ev"].groupby(["dataset", "k", "method"])[["ev_prec", "ev_hit", "ev_ver"]].mean().round(3))
