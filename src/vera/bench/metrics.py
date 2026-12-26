"""Metrics for localisation, typing and evidence retrieval."""
from __future__ import annotations
import re
import numpy as np

TYPE_EQUIV = {"RATE": {"RATE"}, "PRICE": {"PRICE"}, "VOLUME": {"VOLUME", "NEW"}, "DUPLICATE": {"DUPLICATE"},
              "ONE_OFF": {"ONE_OFF"}, "MISPOST": {"MISPOST"}, "UNDERSPEND": {"UNDERSPEND", "LOST"},
              "LOST": {"LOST", "UNDERSPEND"}}


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).split()


def entity_match(values, gold_entities):
    vals = {str(v) for v in values}
    return any(v in gold_entities for v in vals)


def loc_metrics(drivers, gold, ks=(1, 3, 5)):
    out = {}
    hit_rank = None
    for r, d in enumerate(drivers):
        if entity_match(d["values"].values(), gold["entities"]):
            hit_rank = r; break
    for k in ks:
        out[f"hit@{k}"] = float(hit_rank is not None and hit_rank < k)
    out["mrr"] = 0.0 if hit_rank is None else 1.0 / (hit_rank + 1)
    ok_type = lambda d: (d.get("type") in TYPE_EQUIV[gold["type"]] or
                         any(f in TYPE_EQUIV[gold["type"]] for f, _ in d.get("flags", [])))
    out["type_acc"] = float(any(entity_match(d["values"].values(), gold["entities"]) and ok_type(d) for d in drivers))
    tr = next((r for r, d in enumerate(drivers) if entity_match(d["values"].values(), gold["entities"])
               and ok_type(d)), None)
    for k in (1, 3):
        out[f"thit@{k}"] = float(tr is not None and tr < k)
    return out


def ev_metrics(retrieved, gold):
    """retrieved: list of (txn_id, per, ...). Precision, gold-hit, variance-weighted recall."""
    ids = [r[0] for r in retrieved]
    gd = dict(zip(gold["txns"], gold["deltas"]))
    tot = sum(abs(x) for x in gd.values()) or 1e-9
    good = [i for i in ids if i in gd]
    ver = sum(abs(gd[i]) for i in set(good)) / tot
    return {"ev_prec": len(good) / max(1, len(ids)), "ev_hit": float(len(good) > 0),
            "ev_ver": ver, "ev_sar": float(ver >= 0.8), "ev_sar50": float(ver >= 0.5), "ev_n": len(ids)}


# ------------------------------------------------------------------ explanation metrics
from ..explain.verify import parse_numbers, split_sents, tags_in, norm_tags, ValueSet, first_cue  # noqa: E402
from ..attribution.identities import aggregate  # noqa: E402

TYPE_KW = {
    "RATE": ["rate", "price", "per payment", "per transaction", "average payment", "unit cost", "higher payment",
             "cost increase", "increased cost", "higher cost", "more expensive", "larger payment", "higher amount"],
    "PRICE": ["price", "pricing", "discount", "concession", "markdown", "rebate", "surcharge"],
    "VOLUME": ["volume", "quantity", "more invoices", "additional invoice", "number of", "additional order", "more order",
               "extra order", "frequency", "units", "count", "increase in order", "higher demand", "more purchase",
               "additional purchase", "more payments", "additional payments"],
    "DUPLICATE": ["duplicate", "double", "twice", "duplicated", "same invoice"],
    "ONE_OFF": ["one-off", "one off", "one-time", "one time", "single large", "non-recurring", "nonrecurring", "unusual",
                "exceptional", "bulk", "large order", "large payment", "single payment", "single transaction"],
    "MISPOST": ["mispost", "misclass", "miscod", "wrong cost", "wrong account", "posting error", "belongs to another",
                "normally belongs", "reclass", "another department", "another cost", "other cost cent"],
    "UNDERSPEND": ["did not recur", "no payments", "fewer payments", "not incurred", "absence", "absent", "no spending",
                   "underspend", "under-spend", "lower spending", "did not occur", "not paid", "missing", "no longer",
                   "delayed", "stopped", "not recur"],
    "LOST": ["lost", "absent", "absence", "no orders", "no purchases", "did not purchase", "did not recur", "churn",
             "missing", "no longer", "stopped", "did not order", "not purchase", "not recur"],
}


def _n(s):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).split())


def gold_mentioned(sent, gold):
    low = " " + _n(sent) + " "
    for e in gold["entities"]:
        ne = _n(e)
        if not ne:
            continue
        toks = ne.split()
        if len(toks) >= 2 and " " + " ".join(toks[:min(3, len(toks))]) + " " in low:
            return True
        if " " + ne + " " in low:
            return True
    return False


def global_values(scope, L, T, extra=()):
    vals, pcts = [T["B"], T["A"], T["V"], abs(T["V"])] + list(extra), [T["pct"], abs(T["pct"])] + list(extra)
    for d in scope.dims:
        a = aggregate(L, d)
        for c in ["B", "A", "V", "c_rate", "c_vol", "nA", "nB"]:
            vals += list(a[c]) + list(a[c].abs())
        with np.errstate(divide="ignore", invalid="ignore"):
            pcts += list(100 * a.V / a.B.replace(0, np.nan)) + list(100 * a.V / (T["V"] or np.nan))
            pyt = scope.py.groupby(d).amount.sum()
            vals += list(pyt) + list(scope.cy.groupby(d).amount.sum())
            pcts += list((100 * (scope.cy.groupby(d).amount.sum() / pyt - 1)).dropna())
    for c in ["B", "A", "V", "c_rate", "c_vol"]:
        vals += list(L[c]) + list(L[c].abs())
    with np.errstate(divide="ignore", invalid="ignore"):
        pcts += list((100 * L.V / (T["V"] or np.nan)).dropna()) + list((100 * L.V / L.B.replace(0, np.nan)).dropna())
    for df in (scope.cy, scope.py):
        vals += list(df.amount) + list(df.qty)
        if "price" in df:
            vals += list(df.price)
    vals += [scope.py.amount.sum(), scope.cy.amount.sum(), scope.budget.budget.sum()]
    pcts += [100 * (scope.cy.amount.sum() / max(scope.py.amount.sum(), 1e-9) - 1)]
    pcts = [abs(p) for p in pcts] + pcts
    return ValueSet(vals, pcts)


def explain_metrics(text, scope, T, gold, idmap, VS, ids):
    text = norm_tags(text or "")
    sents = split_sents(text)
    nums = parse_numbers(text, ids)
    sup = [VS.supports(n) for n in nums]
    out = {"n_nums": len(nums), "n_unsup": int(len(nums) - sum(sup)),
           "nfr": (sum(sup) / len(nums)) if nums else np.nan,
           "tva": float(any((not n["pct"]) and abs(n["val"] - abs(T["V"])) <= max(n["tol"], 0.005 * abs(T["V"]))
                            for n in nums)),
           "dir": float(first_cue(text, scope.kind)[0] == int(np.sign(T["V"]))),
           "dh": float(any(gold_mentioned(s, gold) for s in sents))}
    typ = 0.0
    kws = TYPE_KW.get(gold["type"], [])
    for i, s in enumerate(sents):
        if gold_mentioned(s, gold):
            win = " ".join(sents[max(0, i - 1): i + 2]).lower()
            if any(k in win for k in kws):
                typ = 1.0; break
    out["typ"] = typ
    cited = []
    for s in sents:
        cited += [t for t in tags_in(s) if t in idmap]
    gd = dict(zip(gold["txns"], gold["deltas"]))
    tot = sum(abs(x) for x in gd.values()) or 1e-9
    ctx = [idmap[t] for t in dict.fromkeys(cited)]
    good = [c for c in ctx if c in gd]
    out.update(cit_n=len(ctx), cit_prec=(len(good) / len(ctx)) if ctx else 0.0, cit_hit=float(len(good) > 0),
               cit_ver=sum(abs(gd[c]) for c in good) / tot,
               trace=(sum(1 for s in sents if any(t.startswith("E") or t in idmap for t in tags_in(s))) / len(sents))
               if sents else 0.0,
               n_sents=len(sents), n_words=len(text.split()))
    return out


# ---------------------------------------------------------- entity-consistent fidelity
def entity_values(scope, L, T, driver_cards=()):
    """For every dimension value: surface names and the values legitimately attributable to it.
    driver_cards: (values-dict, card values) of analysed drivers, attributed to their entities."""
    out = []
    extra = {}
    for vals, cv in driver_cards:
        for d, e in vals.items():
            extra.setdefault((d, e), []).extend(cv)
    tot = [T["B"], T["A"], T["V"], abs(T["V"])]
    for d in scope.dims:
        a = aggregate(L, d).set_index(d)
        cyg = {k: g for k, g in scope.cy.groupby(d)}
        pyg = {k: g for k, g in scope.py.groupby(d)}
        for e, r in a.iterrows():
            v = [r.B, r.A, r.V, abs(r.V), r.c_rate, abs(r.c_rate), r.c_vol, abs(r.c_vol), r.nA, r.nB] + tot
            p = [abs(100 * r.V / r.B) if r.B else 0, abs(100 * r.V / T["V"]) if T["V"] else 0, abs(T["pct"])]
            for g in (cyg.get(e), pyg.get(e)):
                if g is not None:
                    v += list(g.amount) + list(g.qty) + [g.amount.sum()]
                    if "price" in g:
                        v += list(g.price)
            if e in cyg and e in pyg and pyg[e].amount.sum():
                p.append(abs(100 * (cyg[e].amount.sum() / pyg[e].amount.sum() - 1)))
            lv = L[L[d] == e]
            v += list(lv.B) + list(lv.A) + list(lv.V) + list(lv.V.abs()) + list(lv.c_rate) + list(lv.c_vol)
            v += extra.get((d, e), [])
            p += extra.get((d, e), [])
            with np.errstate(divide="ignore", invalid="ignore"):
                p += list((100 * lv.V / (T["V"] or np.nan)).dropna().abs()) + list((100 * lv.V / lv.B.replace(0, np.nan)).dropna().abs())
            names = []
            es = str(e)
            if d == "customer":
                names = [es.lower(), es[1:]]
            elif d == "product":
                code, _, desc = es.partition(" ")
                names = [_n(desc)] if len(_n(desc)) >= 6 else []
                names.append(code.lower())
            else:
                ne = _n(es)
                toks = ne.split()
                names = [" ".join(toks[:3])] if len(ne) >= 5 else []
            out.append((names, ValueSet(v + [abs(x) for x in v], p + [-x for x in p])))
    return out


def enf_score(text, EV, VS, ids):
    """Entity-consistent numeric fidelity: numbers in a sentence that names a ledger entity must be
    attributable to that entity (or to the scope totals)."""
    ok = tot = 0
    for s in split_sents(norm_tags(text or "")):
        nums = parse_numbers(s, ids)
        if not nums:
            continue
        low = " " + _n(s) + " "
        hit = [vs for names, vs in EV if any(nm and (" " + nm + " ") in low for nm in names)]
        for n in nums:
            tot += 1
            if hit:
                ok += any(vs.supports(n) for vs in hit)
            else:
                ok += VS.supports(n)
    return ok / tot if tot else np.nan


# ------------------------------------------------- citation support and valid explanations
def _row_names(scope, tid):
    for df in (scope.cy, scope.py):
        r = df[df.txn_id == tid]
        if len(r):
            r = r.iloc[0]
            if scope.kind == "expense":
                names = [_n(r.vendor), _n(r.account)]
                names = [" ".join(n.split()[:3]) for n in names if len(n) >= 5]
            else:
                code, _, desc = str(r["product"]).partition(" ")
                names = [str(r.customer).lower(), str(r.customer)[1:], code.lower()] + ([_n(desc)] if len(_n(desc)) >= 6 else [])
            vals = [abs(r.amount), r.qty] + ([r.price] if "price" in r else [])
            return names, vals
    return [], []


def csr_score(text, scope, idmap, ids, meta=None):
    """Citation support rate: a cited item supports its sentence when the sentence names the item's
    entity or states one of the item's values.  Also returns the number of dangling citations."""
    card_vals = (meta or {}).get("card_vals") or {}
    ent_names = (meta or {}).get("entity_names") or {}
    ev_driver = (meta or {}).get("ev_driver") or {}
    sup = tot = dangling = 0
    sn = _n(scope.name)
    for s in split_sents(norm_tags(text or "")):
        tags = list(dict.fromkeys(tags_in(s)))
        if not tags:
            continue
        low = " " + _n(s) + " "
        nums = parse_numbers(s, ids)
        for t in tags:
            if t.startswith("T") and t not in idmap or (t.startswith("E") and t not in card_vals):
                dangling += 1; tot += 1; continue
            tot += 1
            names, vals = [], list(card_vals.get(t, []))
            if t == "E0":
                ok = any(c in low for c in ("total", "overall", "budget")) or (sn and sn in low)
            else:
                if t.startswith("E"):
                    names = [_n(x) for x in ent_names.get(int(t[1:]), [])]
                else:
                    names, rv = _row_names(scope, idmap[t])
                    vals += rv
                    if t in ev_driver:
                        names += [_n(x) for x in ent_names.get(int(ev_driver[t][1:]), [])]
                ok = any(nm and (" " + nm + " ") in low for nm in names)
            if not ok and vals:
                VSv = ValueSet(vals + [abs(v) for v in vals], vals)
                ok = any(VSv.supports(n) for n in nums)
            sup += ok
    return (sup / tot if tot else np.nan), dangling, tot
