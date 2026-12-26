"""Accounting-semantic verification stress test.
Single-sentence statements about evidence-card entities are generated with known labels: correct statements and
statements with one corrupted element of the claim tuple c = (e, f, v, d, S) -- wrong entity, wrong field, fabricated
value, wrong direction or wrong cited support.  Phrasings come from families written independently of the
verifier's field lexicon.  The verifier is run on each statement; detection and repair are scored against the labels.
usage: python stress_test.py TASKS.pkl OUT.csv [n_per_category]"""
import sys, re, pickle, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
from vera.explain.methods import prepare, build
from vera.explain.verify import verify_repair, parse_numbers, first_cue, tags_in
from vera.evidence.card import money
from experiments.run_algo import affinity_index

tasks_p, out_p = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 50
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 7)

# phrasing families per field: {E} entity, {V} amount, {D} direction word, {W} spending/revenue word
FAM = {
    "variance": ["{E} contributed {V} to the variance ({D})",
                 "The deviation attributable to {E} is {V}, which is {D}",
                 "{E} moved the result by {V} ({D})",
                 "Relative to plan, {E} accounts for a {D} difference of {V}",
                 "{E} shows a {D} variance of {V}",
                 "The gap between budget and actual for {E} amounts to {V} ({D})"],
    "actual": ["{E} recorded actual {W} of {V}",
               "Actual {W} for {E} came to {V}",
               "{E} reached {V} in the period",
               "In the period, {E} totalled {V} of actual {W}"],
    "budget": ["{E} was budgeted at {V}",
               "The plan for {E} was {V}",
               "{E} had a budget of {V}",
               "The budgeted amount for {E} stood at {V}"],
    "rate": ["The rate component of {E} is {V}",
             "{E}'s price effect amounts to {V}",
             "For {E}, the rate effect was {V}"],
    "volume": ["The volume component of {E} is {V}",
               "{E}'s volume effect amounts to {V}",
               "For {E}, the volume effect was {V}"],
}
DIRW = {("expense", 1): "unfavourable", ("expense", -1): "favourable",
        ("revenue", 1): "favourable", ("revenue", -1): "unfavourable"}
SWAP = {"unfavourable": "favourable", "favourable": "unfavourable"}
CATS = ["correct", "wrong_entity", "wrong_field", "fabricated_value", "wrong_direction", "wrong_support"]


def fields_of(cf):
    return {f: v[0] for f, v in cf.items() if f in FAM and v and np.isfinite(v[0]) and abs(v[0]) >= 10}


tasks = pickle.load(open(tasks_p, "rb"))
tasks = [t for t in tasks if t["task_id"].split("-")[1].isdigit() and int(t["task_id"].split("-")[1]) < 60]
vh = affinity_index()
pool = []                                    # (P, meta) per task with >= 2 drivers
for t in rng.permutation(len(tasks))[:80]:
    P = prepare(tasks[t], vh, None)
    _, meta = build("VERA", P)
    if len(meta["drivers"]) >= 2:
        pool.append((tasks[t]["task_id"], P, meta))
print("tasks with cards:", len(pool), flush=True)

rows = []
for cat in CATS:
    made, tries = 0, 0
    while made < N and tries < 5000:
        tries += 1
        tid, P, meta = pool[rng.integers(len(pool))]
        s, T = P["scope"], P["T"]
        drv, cf, disp, evd = meta["drivers"], meta["card_f"], meta["entity_display"], meta["ev_driver"]
        k = int(rng.integers(1, len(drv) + 1))
        F = fields_of(cf.get(f"E{k}", {}))
        if not F:
            continue
        f = list(F)[rng.integers(len(F))]
        if cat == "wrong_direction" and f != "variance":
            continue
        true_v = F[f]
        val = true_v
        names = {j: {x.lower() for x in meta["entity_names"].get(j, [])} for j in range(1, len(drv) + 1)}
        distinct = lambda j: j != k and not (names[j] & names[k])      # the two drivers share no surface name
        if cat == "wrong_entity":            # the same field of another driver with a different name
            others = [j for j in range(1, len(drv) + 1) if distinct(j) and f in fields_of(cf.get(f"E{j}", {}))
                      and abs(fields_of(cf[f"E{j}"])[f] - true_v) > 0.05 * abs(true_v)]
            if not others:
                continue
            val = fields_of(cf[f"E{others[rng.integers(len(others))]}"])[f]
        elif cat == "wrong_field":           # another field of the same driver
            alt = [g for g, v in F.items() if g != f and abs(v - true_v) > 0.05 * abs(true_v)]
            if not alt:
                continue
            val = F[alt[rng.integers(len(alt))]]
        elif cat == "fabricated_value":      # outside every card value and the rounding window
            val = true_v * float(rng.choice([rng.uniform(1.45, 2.6), rng.uniform(0.3, 0.65)]))
            allv = [abs(x) for vs in meta["card_vals"].values() for x in vs if np.isfinite(x)]
            if any(abs(abs(val) - x) <= 0.35 * x for x in allv):
                continue
        g = drv[k - 1]["g"]
        dword = DIRW[(s.kind, int(np.sign(g)) or 1)]
        if cat == "wrong_direction":
            dword = SWAP[dword]
        fam = FAM[f][rng.integers(len(FAM[f]))]
        ev = [t for t, e in evd.items() if e == f"E{k}"][:1]
        cite = f"[E{k}]" + "".join(f"[{t}]" for t in ev)
        if cat == "wrong_support":           # cite only the items of another driver
            j = [x for x in range(1, len(drv) + 1) if distinct(x)]
            if not j:
                continue
            j = j[rng.integers(len(j))]
            if f in fields_of(cf.get(f"E{j}", {})) and abs(fields_of(cf[f"E{j}"])[f] - true_v) <= 0.05 * abs(true_v):
                continue
            ev2 = [t for t, e in evd.items() if e == f"E{j}"][:1]
            cite = f"[E{j}]" + "".join(f"[{t}]" for t in ev2)
        amount = money(abs(val), s.currency) if f in ("variance",) else money(val, s.currency)
        text = fam.format(E=disp.get(k) or "", V=amount, D=dword,
                          W="spending" if s.kind == "expense" else "revenue") + " " + cite + "."
        out, st = verify_repair(text, s, T, drv, meta["card_vals"], evd, P["ids"], meta["entity_names"], mode="full",
                                entity_display=disp, card_f=cf, complete=False)
        acted = any(st.get(x, 0) for x in ("num_cite_fix", "field_fix", "entity_fix", "num_snap", "dir_fix", "sent_drop"))
        nums = [n for n in parse_numbers(out, P["ids"]) if not n["pct"]]
        if not out.strip():
            repaired = cat != "correct"            # removal is a valid outcome for an unrepairable claim
        elif cat == "wrong_direction":
            repaired = first_cue(out, s.kind)[0] == int(np.sign(g))
        elif cat == "wrong_support":
            repaired = f"[E{k}]" in out or any(f"[{t}]" in out for t in ev)
        else:
            repaired = any(abs(n["val"] - abs(true_v)) <= max(n["tol"], 0.005 * abs(true_v)) for n in nums)
        rows.append(dict(category=cat, task_id=tid, field=f, family=FAM[f].index(fam), text=text, output=out,
                         detected=bool(acted), repaired=bool(repaired) if cat != "correct" else (out.strip() == text.strip()
                                                                                                or not acted),
                         removed=not out.strip(), **{k_: st.get(k_, 0) for k_ in
                                                    ("num_cite_fix", "field_fix", "entity_fix", "num_snap", "dir_fix",
                                                     "sent_drop")}))
        made += 1
    print(cat, made, flush=True)

d = pd.DataFrame(rows)
d.to_csv(out_p, index=False)
err = d[d.category != "correct"]
tp, fn = int(err.detected.sum()), int((~err.detected).sum())
fp = int(d[d.category == "correct"].detected.sum())
p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
print(d.groupby("category")[["detected", "repaired", "removed"]].mean().round(3).to_string())
print(f"precision {p:.3f} recall {r:.3f} F1 {2 * p * r / max(p + r, 1e-9):.3f}  (TP {tp}, FN {fn}, FP {fp})")
