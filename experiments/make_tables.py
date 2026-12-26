"""Paper tables as JSON specs (results/tables/*.json), computed from the result files."""
import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
R = f"{RESULTS}"; T = f"{RESULTS}/tables"; os.makedirs(T, exist_ok=True)


def dump(name, spec):
    json.dump(spec, open(f"{T}/{name}.json", "w"), indent=1, ensure_ascii=False)


def f3(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def bold_best(rows, cols, among, higher=True):
    for c in cols:
        vals = [float(rows[i][c].strip("*")) for i in among if rows[i][c] not in ("–",)]
        if not vals:
            continue
        best = max(vals) if higher else min(vals)
        for i in among:
            if rows[i][c] != "–" and abs(float(rows[i][c]) - best) < 1e-9:
                rows[i][c] = f"**{rows[i][c]}**"
    return rows


def loc_table():
    d = pd.read_csv(f"{R}/test/algo_test.csv"); loc = d[d.kind == "loc"]
    cols = ["hit@1", "hit@3", "mrr", "type_acc", "thit@1"]

    def rows_for(order):
        rows = []
        for m, lab in order:
            r = [lab]
            for ds in ("PGH", "RETAIL"):
                g = loc[(loc.dataset == ds) & (loc.method == m)]
                r += [f3(g[c].mean()) for c in cols]
            rows.append(r)
        return rows
    rows = rows_for([("TopContrib+CT", "TopContrib + CT"), ("Adtributor+CT", "Adtributor + CT"),
                     ("TRACE+CT", "TRACE-Residual + CT"), ("TAVS", "TAVS (ours)")])
    rows = bold_best(rows, range(1, 11), among=range(0, 4))
    hdr = ["Method", "H@1", "H@3", "MRR", "Type", "tH@1", "H@1", "H@3", "MRR", "Type", "tH@1"]
    grp = [["", 1], ["PGH-Ledger (expenditure)", 5], ["UCI-Retail (revenue)", 5]]
    dump("loc", {"header": hdr, "group": grp, "rows": rows, "widths": [0.2] + [0.08] * 10,
                 "rowSpecs": [{}, {}, {}, {"shade": True}],
                 "note": "Held-out test split, 200 tasks per ledger. H@k: Hit@k; Type: a driver on the gold entity carries the gold "
                         "type (K = 5); tH@1: the top-ranked driver is the gold entity with the gold type. +CT: the baselines' "
                         "drivers typed with VERA's rule layer (common typing does not change their ranking)."})
    rows = rows_for([("TAVS", "TAVS"), ("TAVS-noTypes", "w/o component candidates and typing"),
                     ("TAVS-noRules", "w/o rule-induced candidates"), ("TAVS-noRefine", "w/o specificity refinement")])
    for r in rows[1:2]:
        r[4] = r[5] = r[9] = r[10] = "–"
    dump("loc_abl", {"header": hdr, "group": grp, "rows": rows, "widths": [0.28] + [0.072] * 10,
                     "rowSpecs": [{"shade": True}, {}, {}, {}],
                     "note": "Held-out test split; metrics as in Table 2."})


def ev_table(k=10):
    d = pd.read_csv(f"{R}/test/algo_test.csv"); ev = d[(d.kind == "ev") & (d.k == k)]

    def rows_for(order):
        rows = []
        for m, lab in order:
            r = [lab]
            for ds in ("PGH", "RETAIL"):
                g = ev[(ev.dataset == ds) & (ev.method == m)]
                r += [f3(g.ev_prec.mean()), f3(g.ev_hit.mean()), f3(g.ev_ver.mean()), f3(g.ev_sar.mean()), f"{g.ev_n.mean():.1f}"]
            rows.append(r)
        return rows
    hdr = ["Method", "Prec", "Hit", "VER", "SAR", "|S|", "Prec", "Hit", "VER", "SAR", "|S|"]
    grp = [["", 1], ["PGH-Ledger", 5], ["UCI-Retail", 5]]
    rows = rows_for([("BM25", "BM25 (question)"), ("TopAmount", "TopAmount"), ("Cond-TopAmount", "Cond-TopAmount"),
                     ("PIPE-RAG-Ledger", "PIPE-RAG-Ledger"), ("ESR", "ESR (ours)"), ("ESR-min", "ESR-min (card)")])
    rows = bold_best(rows, [1, 2, 3, 4, 6, 7, 8, 9], among=range(0, 5))
    dump("ev", {"header": hdr, "group": grp, "rows": rows, "widths": [0.2] + [0.08] * 10,
                "rowSpecs": [{}, {}, {"rule": True}, {}, {"shade": True}, {"rule": True}],
                "note": f"Evidence budget k = {k}, held-out test split. Rows 3–5 share the TAVS drivers, candidate sets and quotas "
                        "and differ only in the ranking function. Prec: injected-driver precision; Hit: at least one gold posting; "
                        "VER: variance-weighted recall; SAR: share of tasks with VER ≥ 0.8; |S|: postings returned. ESR-min stops "
                        "at sufficiency and is the evidence placed in the card."})
    rows = rows_for([("BM25", "BM25 (question)"), ("TopAmount", "TopAmount"), ("Adtributor+TopAmount", "Adtributor + TopAmount"),
                     ("Cond-BM25", "Cond-BM25"), ("Cond-TopAmount", "Cond-TopAmount"), ("PIPE-RAG-Ledger", "PIPE-RAG-Ledger"),
                     ("ESR", "ESR"), ("ESR-min", "ESR-min"), ("ESR-untyped", "ESR, untyped drivers"),
                     ("ESR-noRules", "ESR, no rule-induced drivers")])
    dump("ev_full", {"header": hdr, "group": grp, "rows": rows, "widths": [0.24] + [0.076] * 10, "size": 16,
                     "rowSpecs": [{}, {}, {"rule": True}, {}, {}, {}, {"shade": True}, {"rule": True}, {}, {}],
                     "note": f"All retrieval variants at k = {k} on the held-out test split; metrics as in Table 3."})


def pertype_table():
    d = pd.read_csv(f"{R}/test/algo_test.csv"); loc = d[d.kind == "loc"]
    ev = d[(d.kind == "ev") & (d.k == 10)]
    names = {"RATE": "Rate", "VOLUME": "Volume", "DUPLICATE": "Duplicate", "ONE_OFF": "One-off", "MISPOST": "Misposting",
             "UNDERSPEND": "Discontinued", "PRICE": "Price", "LOST": "Lost customer"}
    rows, specs = [], []
    for ds, types in (("PGH", ["RATE", "VOLUME", "DUPLICATE", "ONE_OFF", "MISPOST", "UNDERSPEND"]),
                      ("RETAIL", ["PRICE", "VOLUME", "DUPLICATE", "ONE_OFF", "LOST"])):
        for i, t in enumerate(types):
            g = loc[(loc.dataset == ds) & (loc.type == t)]
            e = ev[(ev.dataset == ds) & (ev.type == t)]
            h = lambda m, c="hit@3": f"{g[g.method == m][c].mean():.2f}"
            v = lambda m: f"{e[e.method == m].ev_ver.mean():.2f}"
            rows.append(["PGH-Ledger" if ds == "PGH" and i == 0 else ("UCI-Retail" if i == 0 else ""), names[t],
                         str(len(g[g.method == "TAVS"])), h("TopContrib"), h("TRACE"), h("TAVS"),
                         h("TopContrib+CT", "type_acc"), h("TAVS", "type_acc"), v("Cond-TopAmount"), v("PIPE-RAG-Ledger"), v("ESR")])
            specs.append({"rule": True} if (ds == "RETAIL" and i == 0) else {})
    dump("pertype", {"header": ["Ledger", "Driver type", "n", "TopC H@3", "TRACE H@3", "TAVS H@3", "CT type",
                                "TAVS type", "Cond-TA VER", "PIPE VER", "ESR VER"],
                     "rows": rows, "rowSpecs": specs, "widths": [0.1, 0.12, 0.045] + [0.0919] * 8, "size": 16,
                     "note": "Held-out test split. H@3: Hit@3; type: type accuracy; VER at k = 10 with shared TAVS drivers. CT type: type accuracy of TopContrib + common typing."})




E2E_COLS = [("nfr", "NFR"), ("enf", "ENF"), ("fca", "FCA"), ("vxr", "VXR"), ("tva", "TVA"), ("dir", "DIR"), ("dh", "DH"),
            ("typ", "TYP"), ("csr", "CSR"), ("cit_hit", "Cit-hit"), ("trace", "TRC")]


MAIN_COLS = [("fca", "FCA"), ("vxr", "VXR"), ("dir", "DIR"), ("dh", "DH"), ("typ", "TYP"), ("cit_hit", "Cit-hit"),
             ("trace", "TRC")]


def _e2e_rows(e, order, cols=None):
    cols = cols or E2E_COLS
    rows = []
    for m, lab in order:
        g = e[e.method == m]
        r = [lab]
        for c, _ in cols:
            v = g[c].mean() if c in g else np.nan
            if c == "csr" and (g.n_cit.fillna(0) == 0).all():
                v = np.nan
            r.append(f3(v))
        r.append(f"{g.n_words.mean():.0f}")
        rows.append(r)
    return rows


def e2e_table(path=f"{R}/test/e2e_eval_qwen1.5b.csv", path_d=f"{R}/disjoint/e2e_eval_disjoint.csv"):
    e = pd.read_csv(path)
    order = [("Direct", "Direct prompting"), ("RAG-BM25", "RAG-BM25"), ("RCA-LLM", "RCA-LLM (Adtributor)"),
             ("VA-NSF", "VA-NSF-Variance"), ("VERA-Template", "VERA-Template (no LLM)"), ("VERA-noRepair", "VERA w/o verification"),
             ("VERA", "VERA (ours)")]
    n = e.task_id.nunique()
    rows = bold_best([r[:-1] for r in _e2e_rows(e, order, MAIN_COLS)], range(1, 8), among=[0, 1, 2, 3, 6])
    specs = [{}, {}, {}, {}, {"rule": True}, {}, {"shade": True}]
    if os.path.exists(path_d):
        d = pd.read_csv(path_d)
        nd = d.task_id.nunique()
        rows.append([f"Scope-disjoint split ({nd} tasks unused in design)"] + [""] * 7)
        specs.append({"rule": True, "bold": True})
        dord = [("Direct", "Direct prompting"), ("RCA-LLM", "RCA-LLM (Adtributor)"), ("VERA-noRepair", "VERA w/o verification"),
                ("VERA", "VERA (ours)")]
        rows += [r[:-1] for r in _e2e_rows(d, dord, MAIN_COLS)]
        specs += [{}, {}, {}, {"shade": True}]
    dump("e2e", {"header": ["Method"] + [h for _, h in MAIN_COLS], "rows": rows,
                 "widths": [0.30] + [0.1] * 7, "rowSpecs": specs,
                 "note": f"Qwen2.5-1.5B-Instruct. Upper panel: {n} stratified test tasks (ten per driver type); lower panel: "
                         "scope-disjoint tasks (five per driver type) that played no role in any design decision. FCA: field-level "
                         "claim accuracy; VXR: valid explanation rate; DIR: direction stated correctly; DH/TYP: gold driver and its "
                         "type named; Cit-hit: a gold posting is cited; TRC: share of sentences with a valid citation. Bold: best "
                         "among the LLM systems of the upper panel (rows 1–4 and 7); rows 5–6 use VERA's own card."})


def abl_table(path=f"{R}/test/e2e_eval_qwen1.5b.csv"):
    e = pd.read_csv(path)
    e = e[e.task_id.isin(set(e[e.method == "VERA-PIPE"].task_id))]
    order = [("VERA", "VERA (full)"), ("VERA-noRepair", "w/o verification and repair"), ("VERA-noPointer", "w/o pointers (global check)"),
             ("VERA-noRules", "w/o rule layer"), ("VERA-PIPE", "ESR → PIPE-RAG-Ledger evidence"),
             ("VERA-Template", "LLM → template renderer")]
    rows = [r[:-1] for r in _e2e_rows(e, order, MAIN_COLS)]
    n = e.task_id.nunique()
    dump("e2e_abl", {"header": ["Variant"] + [h for _, h in MAIN_COLS], "rows": rows,
                     "widths": [0.3] + [0.1] * 7,
                     "rowSpecs": [{"shade": True}, {}, {}, {}, {}, {}],
                     "note": f"Qwen2.5-1.5B-Instruct on {n} test tasks (two per driver type); metrics as in Table 4."})


def e2e_disjoint_table(path=f"{R}/disjoint/e2e_eval_disjoint.csv"):
    e = pd.read_csv(path)
    order = [("Direct", "Direct prompting"), ("RCA-LLM", "RCA-LLM (Adtributor)"), ("VERA-Template", "VERA-Template (no LLM)"),
             ("VERA-noRepair", "VERA w/o verification"), ("VERA", "VERA (ours)")]
    rows = [r[:-1] for r in _e2e_rows(e, order, MAIN_COLS)]
    n = e.task_id.nunique()
    dump("e2e_disjoint", {"header": ["Method"] + [h for _, h in MAIN_COLS], "rows": rows,
                          "widths": [0.27] + [0.1043] * 7, "rowSpecs": [{}, {}, {"rule": True}, {}, {"shade": True}],
                          "note": f"Qwen2.5-1.5B-Instruct on {n} tasks of the scope-disjoint split (five per driver type), which were "
                                  "used for no design decision of the verifier; metrics as in Table 4."})


def stress_table(path=f"{R}/stress/stress_test.csv"):
    d = pd.read_csv(path)
    names = [("wrong_entity", "Wrong entity (value of another driver)"), ("wrong_field", "Wrong field (another field of the driver)"),
             ("fabricated_value", "Fabricated value"), ("wrong_direction", "Wrong direction"),
             ("wrong_support", "Wrong support (another driver's items cited)"), ("correct", "Correct statement")]
    rows = []
    for c, lab in names:
        g = d[d.category == c]
        if c == "correct":
            rows.append([lab, str(len(g)), f"{g.detected.mean():.2f}", "–", "–", "–"])
            continue
        rep = (g.repaired & ~g.removed).mean()
        rows.append([lab, str(len(g)), f"{g.detected.mean():.2f}", f"{rep:.2f}", f"{g.removed.mean():.2f}",
                     f"{g.repaired.mean():.2f}"])
    err = d[d.category != "correct"]
    tp, fn, fp = int(err.detected.sum()), int((~err.detected).sum()), int(d[d.category == "correct"].detected.sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    rows.append(["All corrupted statements", str(len(err)), f"{r:.3f}", f"{(err.repaired & ~err.removed).mean():.3f}",
                 f"{err.removed.mean():.3f}", f"{err.repaired.mean():.3f}"])
    dump("stress", {"header": ["Statement category", "n", "Detected", "Repaired", "Removed", "Resolved"], "rows": rows,
                    "widths": [0.4, 0.07, 0.13, 0.13, 0.13, 0.14], "leftAll": False,
                    "rowSpecs": [{}] * 5 + [{"rule": True}, {"rule": True, "bold": True}],
                    "note": "Single-sentence statements about evidence-card entities of test tasks, generated from phrasing families "
                            "written independently of the verifier's lexicon; each corrupted statement alters one element of the "
                            "claim tuple. Detected: the verifier repaired or removed the statement (for correct statements: a false "
                            "alarm). Repaired: the output states the true value, direction or support. Removed: the statement was "
                            "deleted, the intended outcome when no admissible value exists. Resolved: repaired or removed. "
                            f"Detection precision / recall / F1: {p:.3f} / {r:.3f} / {2 * p * r / (p + r):.3f}."})


def eff_table(path=f"{R}/test/e2e_eval_qwen1.5b.csv"):
    e = pd.read_csv(path)
    order = [("Direct", "Direct prompting"), ("RAG-BM25", "RAG-BM25"), ("RCA-LLM", "RCA-LLM"), ("VA-NSF", "VA-NSF-Variance"),
             ("VERA-Template", "VERA-Template"), ("VERA", "VERA")]
    rows = []
    for m, lab in order:
        g = e[e.method == m]
        rounds = f"{g.rounds.mean():.2f}" if m == "VA-NSF" else ("0" if m == "VERA-Template" else "1")
        rows.append([lab, rounds, f"{g.prompt_tokens.mean():,.0f}", f"{g.completion_tokens.mean():.0f}",
                     f"{g.gen_sec.median():.1f}"])
    dump("eff", {"header": ["Method", "LLM calls", "Prompt tokens", "Output tokens", "Median s / task"], "rows": rows,
                 "widths": [0.32, 0.17, 0.17, 0.17, 0.17],
                 "note": "Means per explanation (prompt and output tokens summed over all calls); latency of LLM generation on two "
                         "CPU cores. The deterministic stages (rule layer, TAVS, ESR, card, verifier) add well under a second per scope."})


def repair_table(path=f"{R}/test/e2e_eval_qwen1.5b.csv"):
    e = pd.read_csv(path)
    v = e[e.method == "VERA"]
    a = e[e.method == "VA-NSF"]
    rows = [["VERA verifier: numerals verified as written", f"{v.num_ok.mean():.2f}"],
            ["  citation repairs (value carried by an uncited item)", f"{v.num_cite_fix.mean():.2f}"],
            ["  field repairs (value of another field of the same entity)", f"{v.field_fix.mean():.2f}"],
            ["  entity repairs (value of another entity's field)", f"{v.entity_fix.mean():.2f}"],
            ["  rounding repairs (≤ 30% copying slip)", f"{v.num_snap.mean():.2f}"],
            ["  sentences removed (incl. truncated fragments)", f"{v.sent_drop.mean():.2f}"],
            ["  direction cues corrected", f"{v.dir_fix.mean():.2f}"],
            ["  citations added / expanded", f"{v.tag_add.mean():.2f}"],
            ["  entity names inserted", f"{v.ent_add.mean():.2f}"],
            ["  total-variance sentences prepended", f"{v.total_add.mean():.2f}"],
            ["  material drivers completed", f"{v.cov_add.mean():.2f}"],
            ["  sentences removed by the final re-verification", f"{v.final_drop.mean():.3f}"],
            ["VA-NSF: actor calls (1 + repair rounds)", f"{a.rounds.mean():.2f}"],
            ["  constraint violations in the first AST", f"{a.viol_first.mean():.2f}"],
            ["  constraint violations in the kept AST", f"{a.viol_last.mean():.2f}"],
            ["  claims kept / generated", f"{a.n_kept.mean():.2f} / {a.n_claims.mean():.2f}"],
            ["  explanations whose last AST has no violation", f"{(a.viol_last == 0).mean():.3f}"],
            ["  abstentions", f"{a.abstain.mean():.3f}"]]
    dump("repair", {"header": ["Statistic (mean per explanation)", "Value"], "rows": rows, "widths": [0.78, 0.22],
                    "leftAll": False, "rowSpecs": [{}] * 12 + [{"rule": True}] + [{}] * 5})


def alloc_table():
    a = pd.read_csv(f"{R}/test/alloc_test.csv")
    loc, ev = a[a.kind == "loc"], a[(a.kind == "ev") & (a.k == 10)]
    names = {"amount": "Prior amount mix (default)", "count": "Prior payment-count mix", "equal": "Equal split",
             "blend": "50/50 blend of amount mix and equal split"}
    rows = []
    for al in ("amount", "count", "equal", "blend"):
        r = [names[al]]
        for ds in ("PGH", "RETAIL"):
            l = loc[(loc.dataset == ds) & (loc.alloc == al)]
            e = ev[(ev.dataset == ds) & (ev.alloc == al)]
            r += [f"{l[l.method == 'TAVS']['hit@1'].mean():.2f} / {l[l.method == 'TopContrib']['hit@1'].mean():.2f}",
                  f"{l[l.method == 'TAVS'].mrr.mean():.3f} / {l[l.method == 'TopContrib'].mrr.mean():.3f}",
                  f"{e[e.method == 'ESR'].ev_hit.mean():.2f} / {e[e.method == 'TopAmount'].ev_hit.mean():.2f}"]
        rows.append(r)
    dump("alloc", {"header": ["Counterparty budget allocation", "H@1", "MRR", "Ev. hit", "H@1", "MRR", "Ev. hit"],
                   "group": [["", 1], ["PGH-Ledger", 3], ["UCI-Retail", 3]],
                   "rows": rows, "widths": [0.30, 0.10, 0.14, 0.11, 0.10, 0.14, 0.11], "size": 16,
                   "rowSpecs": [{"shade": True}, {}, {}, {}],
                   "note": "First 100 test tasks per ledger. Each cell: TAVS / TopContrib (localisation) or ESR / TopAmount "
                           "(evidence hit at k = 10). The budget lines themselves are unchanged; only their split over counterparties varies."})


def sens_table():
    s = pd.read_csv(f"{R}/test/sens_dev.csv")
    lab = {"theta": "θ (refinement)", "w_rule": "w_rule (rule weight)", "eps": "ε (stopping)", "K": "K (drivers)", "rho": "ρ (sufficiency)"}
    default = {"theta": 0.5, "w_rule": 1.0, "eps": 0.03, "K": 5, "rho": 0.8}
    rows, specs = [], []
    for p in ("theta", "w_rule", "eps", "K", "rho"):
        sub = s[s.param == p]
        for i, v in enumerate(sorted(sub.value.unique())):
            r = [lab[p] if i == 0 else "", (f"{v:g}" + (" *" if abs(v - default[p]) < 1e-9 else ""))]
            for ds in ("PGH", "RETAIL"):
                t = sub[(sub.dataset == ds) & (sub.value == v) & (sub.method == "TAVS")]
                e = sub[(sub.dataset == ds) & (sub.value == v) & (sub.method == "ESR-min")]
                r += [f"{t.mrr.mean():.3f}", f"{t.type_acc.mean():.3f}",
                      (f"{e.ev_ver.mean():.3f} / {e.ev_n.mean():.1f}" if len(e) else "–")]
            rows.append(r); specs.append({"rule": True} if i == 0 and p != "theta" else {})
    dump("sens", {"header": ["Parameter", "Value", "MRR", "Type", "ESR-min VER / |S|", "MRR", "Type", "ESR-min VER / |S|"],
                  "group": [["", 2], ["PGH-Ledger", 3], ["UCI-Retail", 3]],
                  "rows": rows, "rowSpecs": specs, "widths": [0.17, 0.08, 0.1, 0.1, 0.17, 0.1, 0.1, 0.18], "size": 16,
                  "note": "Development split, first 100 tasks per ledger; one parameter varied at a time, others at their defaults (*). "
                          "ESR-min statistics are shown where the parameter affects retrieval (K, ρ)."})


def bb_table():
    frames = []
    for tag, lab in (("qwen0.5b", "Qwen2.5-0.5B"), ("qwen1.5b", "Qwen2.5-1.5B"), ("qwen7b", "Qwen2.5-7B")):
        p = f"{R}/test/e2e_eval_{tag}.csv"
        if os.path.exists(p):
            frames.append(pd.read_csv(p).assign(bb=lab))
    e = pd.concat(frames)
    tasks = set(e[e.bb == "Qwen2.5-7B"].task_id) if (e.bb == "Qwen2.5-7B").any() else set(e[e.bb == "Qwen2.5-0.5B"].task_id)
    e = e[e.task_id.isin(tasks)]
    cols = [("fca", "FCA"), ("vxr", "VXR"), ("dir", "DIR"), ("dh", "DH"), ("typ", "TYP"), ("cit_hit", "Cit-hit"), ("trace", "TRC")]
    rows, specs = [], []
    for bb in ("Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B"):
        for i, (m, ml) in enumerate((("Direct", "Direct"), ("RCA-LLM", "RCA-LLM"), ("VERA-noRepair", "VERA w/o repair"), ("VERA", "VERA"))):
            g = e[(e.bb == bb) & (e.method == m)]
            if not len(g):
                continue
            rows.append([bb if i == 0 else "", ml] + [f3(g[c].mean()) for c, _ in cols])
            specs.append({"rule": True} if i == 0 and bb != "Qwen2.5-0.5B" else ({"shade": True} if m == "VERA" else {}))
    dump("bb", {"header": ["Backbone", "Method"] + [h for _, h in cols], "rows": rows, "rowSpecs": specs,
                "widths": [0.17, 0.18] + [0.0929] * 7, "size": 16,
                "note": f"{len(tasks)} test tasks (one per driver type: the first of each type in the end-to-end sample); metrics as in "
                        "Table 4. RCA-LLM was not run with the 7B backbone."})


def case_table(path=f"{R}/test/e2e_eval_qwen1.5b.csv", tid="PGH-0022"):
    e = pd.read_csv(path)
    def cut(t, n=75):
        w = str(t).replace("**", "").split()
        return " ".join(w[:n]) + (" …" if len(w) > n else "")
    assess = {
        "Direct": "Calls the favourable underspend unfavourable; lists account-level gaps and misses the misposted vendor; no evidence.",
        "RCA-LLM": "Wrong direction; Adtributor drivers do not include the misposted vendor; no posting is cited.",
        "VA-NSF": "Every claim AST violated a constraint after repair, so the method abstained.",
        "VERA-Template": "Exact and traceable; renders the three typed drivers with fixed wording.",
        "VERA": "Correct total and direction; names the misposted vendor with its type and the two offsetting drivers, each linked to its card entry and postings.",
    }
    names = {"Direct": "Direct", "RCA-LLM": "RCA-LLM", "VA-NSF": "VA-NSF-Variance", "VERA-Template": "VERA-Template", "VERA": "VERA"}
    rows = []
    for m in ("Direct", "RCA-LLM", "VA-NSF", "VERA-Template", "VERA"):
        r = e[(e.task_id == tid) & (e.method == m)].iloc[0]
        txt = r.final if isinstance(r.final, str) and r.final.strip() else "(abstained)"
        rows.append([names[m], cut(txt, 70 if m == "VERA" else 42), assess[m]])
    dump("case", {"header": ["Method", "Explanation (verbatim excerpt)", "Assessment"], "rows": rows,
                  "widths": [0.14, 0.56, 0.30], "size": 16, "leftAll": True,
                  "rowSpecs": [{}, {}, {}, {}, {"shade": True}],
                  "note": "Task PGH-0022: non-personnel spending of the Bureau of Animal Care and Control in FY2024 (budget $674,007, "
                          "actual $528,865, variance −$145,142, favourable). Injected driver: payments of MOTOROLA SOLUTIONS INC that "
                          "belong to another cost centre (misposting, +$45,894). Outputs of Qwen2.5-1.5B-Instruct after each method's "
                          "post-processing; ellipses mark omissions. Shares are relative to the net scope variance: the card and "
                          "VERA's text keep their sign (negative for a driver opposite to the net variance), the template reports "
                          "magnitudes."})


def disjoint_table():
    d = pd.read_csv(f"{R}/disjoint/algo_disjoint.csv")
    loc, ev = d[d.kind == "loc"], d[(d.kind == "ev") & (d.k == 10)]
    rows = []
    for m, lab in (("TopContrib+CT", "TopContrib + CT"), ("Adtributor+CT", "Adtributor + CT"), ("TRACE+CT", "TRACE-Residual + CT"),
                   ("TAVS", "TAVS (ours)")):
        r = [lab]
        for ds in ("PGH", "RETAIL"):
            g = loc[(loc.dataset == ds) & (loc.method == m)]
            r += [f3(g["hit@1"].mean()), f3(g.mrr.mean()), f3(g.type_acc.mean()), f3(g["thit@1"].mean())]
        rows.append(r)
    rows = bold_best(rows, range(1, 9), among=range(0, 4))
    rows2 = []
    for m, lab in (("TopAmount", "TopAmount"), ("Cond-TopAmount", "Cond-TopAmount"), ("PIPE-RAG-Ledger", "PIPE-RAG-Ledger"), ("ESR", "ESR (ours)")):
        r = [lab]
        for ds in ("PGH", "RETAIL"):
            g = ev[(ev.dataset == ds) & (ev.method == m)]
            r += [f3(g.ev_prec.mean()), f3(g.ev_hit.mean()), f3(g.ev_ver.mean()), "–"]
        rows2.append(r)
    rows2 = bold_best(rows2, [1, 2, 3, 5, 6, 7], among=range(0, 4))
    hdr2 = ["Evidence (k = 10)", "Prec", "Hit", "VER", "", "Prec", "Hit", "VER", ""]
    dump("disjoint", {"header": ["Localisation", "H@1", "MRR", "Type", "tH@1", "H@1", "MRR", "Type", "tH@1"],
                      "group": [["", 1], ["PGH-Ledger (FY2022 scopes)", 4], ["UCI-Retail (small scopes)", 4]],
                      "rows": rows + [hdr2] + rows2, "widths": [0.24] + [0.095] * 8, "size": 16,
                      "rowSpecs": [{}, {}, {}, {"shade": True}, {"rule": True, "bold": True}, {}, {}, {}, {"shade": True}],
                      "note": "Scope-disjoint split: 100 tasks per ledger on scopes used in neither the development nor the test "
                              "split (seed 2). Hyperparameters and models unchanged; TRACE-Residual is cross-fitted by organisational unit."})


def qa_table(path=f"{R}/qa/qa_eval.csv", path7=f"{R}/qa/qa_eval_7b.csv"):
    q = pd.read_csv(path)
    q7 = pd.read_csv(path7) if os.path.exists(path7) else q.iloc[0:0]
    q7 = q7[q7.method.isin(["VERA", "VERA (unverified)"])].assign(method=lambda d: d.method + " 7B")
    q = pd.concat([q, q7])
    acc = {}
    for lab, f in (("Route 1.5B", f"{R}/qa/route_qwen1.5b.jsonl"), ("Route 7B", f"{R}/qa/route_qwen7b.jsonl")):
        rr = pd.read_json(f, lines=True)
        acc[lab] = (rr.pred == rr.intent).mean()
    v = q[q.method == "VERA"]
    acc["QTemplate (keyword routing)"] = v.routed_ok.mean()
    acc["QTemplate (oracle intent)"] = 1.0
    # main table
    order = [("QTemplate (oracle intent)", "Template given the true intent†"), ("Template (non-adaptive)", "Non-adaptive template"),
             ("QTemplate (keyword routing)", "Keyword-routed template"), ("Route 7B", "VERA, intent-guided rendering"),
             ("VERA 7B", "VERA, verified free-form generation")]
    rows = []
    for m, lab in order:
        g = q[q.method == m]
        rows.append([lab, f3(acc[m]) if m in acc else "–", f3(g.score.mean()), f3(g[g.variant > 0].score.mean()),
                     f3(g[g.variant == 2].score.mean()), f3(g.vxr.mean())])
    rows = bold_best(rows, range(1, 6), among=list(range(1, len(rows))))
    n = v.task_id.nunique()
    dump("qa", {"header": ["System (same card and facets)", "Intent acc.", "Score", "Paraphrased", "Free paraphr.", "VXR"],
                "rows": rows, "widths": [0.36, 0.128, 0.128, 0.128, 0.128, 0.128],
                "rowSpecs": [{}, {"rule": True}, {}, {}, {"shade": True}],
                "note": f"{n} test tasks × 5 analyst intents (110 questions, 96 scored); LLM: Qwen2.5-7B-Instruct. Score: mean "
                        "intent-specific score in [0, 1] computed from the ledger and the injected ground truth; Paraphrased / Free "
                        "paraphr.: questions without the canonical wording / without intent keywords; VXR: answers without "
                        "unsupported numerals or field errors. †Reference given the analyst's true intent. Per-intent results and "
                        "the 1.5B backbone: Supplementary Table S4."})
    # appendix table
    order = [("QTemplate (oracle intent)", "Template, true intent†"), ("Template (non-adaptive)", "Template, non-adaptive"),
             ("QTemplate (keyword routing)", "Template, keyword routing"),
             ("Route 1.5B", "Intent-guided rendering (1.5B)"), ("Route 7B", "Intent-guided rendering (7B)"),
             ("VERA", "Free-form generation (1.5B)"), ("VERA 7B", "Free-form generation (7B)")]
    intents = [("overall", "Overall"), ("contributors", "Contrib."), ("duplicates", "Dupl."), ("offsets", "Offsets"),
               ("priority", "Priority")]
    rows = []
    for m, lab in order:
        g = q[q.method == m]
        r = [lab] + [f3(g[g.intent == i].score.mean()) for i, _ in intents]
        r += [f3(g[g.variant == 0].score.mean()), f3(g[g.variant > 0].score.mean()), f3(g.score.mean()), f3(g.vxr.mean()),
              f"{g.n_words.mean():.0f}"]
        rows.append(r)
    rows = bold_best(rows, range(1, 10), among=list(range(1, len(rows))))
    dump("qa_full", {"header": ["Method"] + [h for _, h in intents] + ["Canon.", "Para.", "All", "VXR", "Words"], "rows": rows,
                     "widths": [0.24] + [0.077] * 5 + [0.0676] * 5, "size": 16,
                     "rowSpecs": [{}, {"rule": True}, {}, {"rule": True}, {}, {"rule": True}, {}],
                     "note": "Question-adaptive experiment by intent and phrasing (Canon.: canonical wording; Para.: paraphrased). "
                             f"Unverified free-form answers are valid in {100 * q[q.method == 'VERA (unverified)'].vxr.mean():.1f}% "
                             f"(1.5B) and {100 * q[q.method == 'VERA (unverified) 7B'].vxr.mean():.1f}% (7B) of the questions."})


def data_table():
    """Table 1: statistics of the two ledgers and of VarBench (from results/data_stats.json, see data_stats.py)."""
    s = json.load(open(f"{R}/data_stats.json"))
    p, r = s["PGH"], s["RETAIL"]
    rows = [
        ["Source", "City of Pittsburgh general ledger", "UCI Online Retail II"],
        ["Ledger kind / sign convention", "Expenditure (actual > budget unfavourable)", "Revenue (actual < plan unfavourable)"],
        ["Raw lines", f"{s['PGH_raw_rows_2021_2024']:,} (FY2021–2024)", f"{s['RETAIL_raw_rows']:,} (Dec 2009–Dec 2011)"],
        ["Lines after filtering", f"{s['PGH_gf_nonpersonnel_rows']:,}", f"{s['RETAIL_clean_rows']:,}"],
        ["Scope / prior period", "Cost centre × FY2023, FY2024 / previous FY", "Country × month of 2011 / same month 2010"],
        ["Scopes", str(p["scopes"]), str(r["scopes"])],
        ["Current / prior postings in scopes", f"{p['cy_txn']:,} / {p['py_txn']:,}", f"{r['cy_txn']:,} / {r['py_txn']:,}"],
        ["Budget lines (grain d0)", f"{p['budget_lines']:,} (object account)", f"{r['budget_lines']:,} (product)"],
        ["Mean d0 / d1 values per scope", f"{p['accounts_or_products']} accounts / {p['vendors_or_customers']} vendors",
         f"{r['accounts_or_products']} products / {r['vendors_or_customers']} customers"],
        ["Budget source", "Adopted operating budget (ledger B4)", "Prior-year quantity × 1.05 at prior price"],
        ["Median |scope variance| / budget", f"{p['median_abs_var_pct']:.1f}%", f"{r['median_abs_var_pct']:.1f}%"],
        ["Variance components", "Average payment (rate) / payment frequency", "Price / volume (quantity, mix)"],
        ["Control tests", "Duplicate, affinity, one-off", "Duplicate, one-off"],
        ["VarBench tasks (dev + test)", "200 + 200: rate, volume, duplicate, one-off, misposting, discontinued",
         "200 + 200: price, volume, duplicate, one-off, lost customer"],
    ]
    dump("data", {"header": ["Property", "PGH-Ledger", "UCI-Retail"], "rows": rows, "widths": [0.28, 0.38, 0.34]})


if __name__ == "__main__":
    # usage: python make_tables.py [name ...]  (default: every table)
    names = sys.argv[1:] or [k[:-6] for k, v in list(globals().items()) if k.endswith("_table") and callable(v)]
    for f in names:
        globals()[f + "_table"]()
        print("table", f)
