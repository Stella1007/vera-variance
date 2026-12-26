"""Accounting-semantic claims.

A numeric claim is c = (e, f, v, d, S): entity e, accounting field f, value v, direction d and
support set S (the evidence items cited by the sentence).  Fields are recognised from a small
accounting lexicon around each number; the same parser serves the verifier (against the
evidence card) and the evaluation (against ground truth recomputed from the ledger).
"""
from __future__ import annotations
import re
import numpy as np
from ..explain.verify import parse_numbers, strip_ids, split_sents, norm_tags

FIELDS = ("budget", "actual", "variance", "pct_budget", "share", "rate", "volume", "amount", "price")

_L = [  # (pattern matched at the END of the left context, field)
    (r"(price|rate|unit[- ]cost)[- ](component|effect|variance|impact)( of| was| is| at|:)?", "rate"),
    (r"(volume|quantity|count)[- ](component|effect|variance|impact)( of| was| is| at|:)?", "volume"),
    (r"(budget(ed)?|plan(ned)?|planned (spending|revenue|sales))( amount)?( of| was| is| at| totall?ing|:)?", "budget"),
    (r"(actual(ly)?|spent|spending|revenue|sales|rose to|fell to|increased to|decreased to|dropped to|reached|"
     r"totall?ed|came in at|amounted to|generated|recorded)( spending| revenue| sales| amount| of| was| were| at| totall?ing|:)?", "actual"),
    (r"(variance|overspend(ing)?|overrun|shortfall|deficit|surplus|savings?|gap|deviation|difference|"
     r"contributed|contribution|accounts? for|accounting for|added|exceeded( the)?( budget| plan)?( by)?|"
     r"over (budget|plan) by|under (budget|plan) by|above (budget|plan) by|below (budget|plan) by|"
     r"(increase|decrease|rise|drop|decline|fall|reduction|loss|growth)( of| by)?|"
     r"(increased|decreased|rose|dropped|declined|fell|grew) by|short by|unfavou?rable|favou?rable)"
     r"( variance| amount| contribution)?( of| was| is| at| by|:)?", "variance"),
    (r"(payment|invoice|transaction|posting|line|order|purchase|charge|bill|entry)( amount)?( of| for| was| totall?ing|:)?", "amount"),
    (r"(budget(ed)?|plan(ned)?)( [a-z0-9&'/\-]+){1,5} (was|were|is|of|at|totall?ed|stood at)", "budget"),
    (r"(actual|revenue|spending|sales|expenditure)( [a-z0-9&'/\-]+){1,5} (was|were|of|reached|totall?ed|came to|stood at)", "actual"),
    (r"(variance|overspend|overrun|shortfall|deficit|surplus)( [a-z0-9&'/\-]+){1,6} (is|was|were|of|at|totall?ed|stood at|came to|amounted to)", "variance"),
    (r"(@|at a price of|unit price( of)?|priced at)", "price"),
]
_R = [  # (pattern matched at the START of the right context, field)
    (r"(over|under|above|below) (the )?(budget|plan)", "variance"),
    (r"(unfavou?rable|favou?rable|adverse)", "variance"),
    (r"(variance|overspend|overrun|shortfall|increase|decrease|deficit)", "variance"),
    (r"(budget(ed)?|planned|plan)\b", "budget"),
    (r"(in|of) (actual )?(spending|revenue|sales)", "actual"),
    (r"((in|of|as|from) (the |its |a )?)?(price|rate) (component|effect|variance)", "rate"),
    (r"((in|of|as|from) (the |its |a )?)?volume (component|effect|variance)", "volume"),
]
_STRONG_R = re.compile(r"^\s*((over|under|above|below) (the )?(budget|plan)|(more|less|lower|higher) than (the |its )?(budget|plan|planned|budgeted))")
# rate / volume components named before the numeral, possibly with a short predicate in between
# ("the volume variance was unfavourable at", "the volume component of the X account variance is")
_RV = re.compile(r"\b(price|rate|unit[- ]cost|volume|quantity|count)[- ](component|effect|variance|impact)"
                 r"(?! contribution)((?: (?!and\b|while\b|but\b|whereas\b|total\b|overall\b|net\b|contribut[a-z]*\b|drivers?\b|accounted\b|accounting\b)"
                 r"[a-z0-9&'/\-.]+){0,9}?)\s*(of|was|is|were|at|amounts? to|stood at|totall?ing|:)?\s*$")
_RV_FIELD = {"price": "rate", "rate": "rate", "unit cost": "rate", "unit-cost": "rate", "volume": "volume",
             "quantity": "volume", "count": "volume"}
_LP = [(re.compile(p + r"\s*$"), f) for p, f in _L]
_RP = [(re.compile(r"^\s*" + p), f) for p, f in _R]
_SHARE = re.compile(r"^\s*(of|of the) (the )?(total|overall|scope|net)? ?variance|^\s*share")
_SHARE_L = re.compile(r"(share|accounts? for|accounting for|represent(s|ing)?|responsible for|driv(es|ing))[^.]{0,25}$")
_PCTB = re.compile(r"^\s*(of|of the|relative to|versus|vs\.?) (the )?(its )?(budget|plan)|^\s*(over|under|above|below) (budget|plan)")


_HEAD = [  # modifiers after a field's head noun ("variance in sales revenue", "price component of this variance")
    (re.compile(r"\b(variance|deviation|overspend(?:ing)?|overrun|shortfall|surplus|savings?|underspend(?:ing)?|"
                r"budget(?:ed amount)?|plan)"
                r" (?:in|of|for) (?:the |its |their |total |overall )*(?:[a-z\-]+ ){0,3}"
                r"(?:spending|revenue|sales|expenditures?)\b"), r"\1"),
    (re.compile(r"\b((?:price|rate|unit[- ]cost|volume|quantity|count|mix)[- ](?:component|effect))"
                r" (?:of|in|within) (?:this|the|its|that|their) (?:[a-z\-]+ ){0,2}(?:variance|contribution|change|difference|driver|deviation)\b"),
     r"\1"),
]


def _head(left):
    for p, r in _HEAD:
        left = p.sub(r, left)
    return left


def typed_numbers(s, ids=()):
    """Numbers of a sentence with the accounting field they are attached to (None if unknown)."""
    clean = strip_ids(norm_tags(s))
    nums = parse_numbers(s, ids)
    out = []
    for i, n in enumerate(nums):
        st, en = n["span"]
        prev_end = nums[i - 1]["span"][1] if i else 0
        nxt = nums[i + 1]["span"][0] if i + 1 < len(nums) else len(clean)
        left = clean[max(prev_end, st - 70):st].lower()
        left = re.sub(r"\s+", " ", re.sub(r"[\$£€]|gbp\s?|usd\s?", "", left)).rstrip()
        left = _head(re.sub(r"[\s\-–−(]+$", "", left))
        left = re.sub(r"(new|unbudgeted|lost|absent)( [a-z]+)? spending/sales", r"\1 item", left)
        left = re.sub(r"\bun(budgeted|planned)\b", "new", left)
        left_rv = clean[max(prev_end, st - 120):st].lower()
        left_rv = re.sub(r"\s+", " ", re.sub(r"[\$£€]|gbp\s?|usd\s?", "", left_rv))
        left_rv = re.sub(r"[\s\-–−(]+$", "", left_rv)
        right = clean[en:min(nxt, en + 40)].lower()
        f = None
        if n["pct"]:
            if _PCTB.search(right):
                f = "pct_budget"
            elif _SHARE.search(right) or _SHARE_L.search(left):
                f = "share"
            elif re.search(r"(variance|over|under|above|below|increase|decrease|deviation)[^.]{0,20}$", left):
                f = "pct_budget"
        elif _STRONG_R.search(right):
            f = "variance"
        else:
            best = None
            for p, fl in _LP:
                m = p.search(left)
                if m and (best is None or m.start() > best[0]):
                    best = (m.start(), fl)
            rv = _RV.search(left_rv)
            if rv and len(left_rv) - rv.start() <= 110 and (best is None or best[1] not in ("budget", "actual")
                                                        or best[0] < rv.start()):
                f = _RV_FIELD[rv.group(1).replace("-", " ") if rv.group(1).startswith("unit") else rv.group(1)]
            elif best is not None and len(left) - best[0] <= 45:
                f = best[1]
            else:
                for p, fl in _RP:
                    if p.search(right):
                        f = fl; break
                if f is None and best is not None:
                    f = best[1]
        out.append(dict(n, field=f))
    return out


# ---------------------------------------------------------------- card-side field table
def card_fields(scope, drivers, T, ev_rows):
    """item id -> {field: [values]} for the evidence card (absolute values for amounts)."""
    a = abs
    F = {"E0": {"budget": [T["B"]], "actual": [T["A"]], "variance": [a(T["V"])], "pct_budget": [a(T["pct"])]}}
    for k, d in enumerate(drivers, 1):
        share = 100 * d["g"] / T["V"] if abs(T["V"]) > 1e-9 else 0.0
        f = {"variance": [a(d["g"])], "share": [a(share)] + [100 * sh for _, sh in d.get("flags", [])]}
        if d["kind"] == "elem":
            f.update(budget=[d["B"]], actual=[d["A"]], rate=[a(d["c_rate"])], volume=[a(d["c_vol"])])
            if d["B"]:
                f["pct_budget"] = [a(100 * (d["A"] - d["B"]) / d["B"])]
        F[f"E{k}"] = f
    for tag, row in ev_rows.items():
        f = {"amount": [a(row["amount"])]}
        if "price" in row:
            f["price"] = [row["price"]]
        F[tag] = f
    return F


COMPAT = {"actual": ("actual", "amount"), "amount": ("amount", "actual", "variance"),
          "variance": ("variance", "amount")}


def fvals(fd, f):
    """Values of field f (and of its granularity-compatible fields) in a field dict."""
    out = []
    for ff in COMPAT.get(f, (f,)):
        out += fd.get(ff, [])
    return out


def has_field(fd, f):
    return any(ff in fd for ff in COMPAT.get(f, (f,)))


def matches(n, values):
    return any(abs(abs(n["val"]) - abs(v)) <= n["tol"] for v in values if np.isfinite(v))


# ------------------------------------------------------------- ground-truth field table
def _n(s):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).split())


def truth_fields(scope, L, T, driver_cards=()):
    """Ground truth recomputed from the ledger: scope-level fields and, for every dimension
    value, its names and field values (element level, its leaves, its postings, and the
    analysed driver groups attributed to it)."""
    from ..attribution.identities import aggregate
    a = abs
    tv = T["V"] or np.nan
    scope_f = {"budget": [T["B"]], "actual": [T["A"]], "variance": [a(T["V"])], "pct_budget": [a(T["pct"])],
               "share": [100.0], "amount": [], "price": []}
    for df in (scope.cy, scope.py):
        scope_f["amount"] += list(df.amount.abs())
        if "price" in df:
            scope_f["price"] += list(df.price)
    extra = {}
    for vals, f in driver_cards:
        for d, e in vals.items():
            ex = extra.setdefault((d, e), {})
            for k, v in f.items():
                ex.setdefault(k, []).extend(v)
    ents = []
    for d in scope.dims:
        ag = aggregate(L, d).set_index(d)
        cyg = {k: g for k, g in scope.cy.groupby(d)}
        pyg = {k: g for k, g in scope.py.groupby(d)}
        for e, r in ag.iterrows():
            lv = L[L[d] == e]
            f = {"budget": [r.B] + list(lv.B), "actual": [r.A] + list(lv.A),
                 "variance": [a(r.V)] + list(lv.V.abs()), "rate": [a(r.c_rate)] + list(lv.c_rate.abs()),
                 "volume": [a(r.c_vol)] + list(lv.c_vol.abs()), "amount": [], "price": [],
                 "pct_budget": [a(100 * r.V / r.B)] if r.B else [],
                 "share": [a(100 * r.V / tv)] + list((100 * lv.V / tv).abs())}
            with np.errstate(divide="ignore", invalid="ignore"):
                f["pct_budget"] += list((100 * lv.V / lv.B.replace(0, np.nan)).abs().dropna())
            for g in (cyg.get(e), pyg.get(e)):
                if g is not None:
                    f["amount"] += list(g.amount.abs()) + [a(g.amount.sum())]
                    f["actual"] += [g.amount.sum()]
                    if "price" in g:
                        f["price"] += list(g.price)
            if "bprice" in lv:
                f["price"] += list(lv.bprice)
            for k, v in extra.get((d, e), {}).items():
                f.setdefault(k, []).extend(v)
            es = str(e)
            if d == "customer":
                names = [es.lower(), es[1:]]
            elif d == "product":
                code, _, desc = es.partition(" ")
                names = ([_n(desc)] if len(_n(desc)) >= 6 else []) + [code.lower()]
            else:
                ne = _n(es); toks = ne.split()
                names = [" ".join(toks[:3])] if len(ne) >= 5 else []
            ents.append((names, f, (d, e)))
    return scope_f, ents


SCOPE_CUES = ("total", "overall", "in aggregate", "net ", "scope", "department", "cost cent")


def fca_counts(text, truth, ids, scope_name="", cite_keys=None):
    """Field-level claim accuracy.  A field-bound numeral is correct when it equals that field of the entity
    the claim is about: the entity named last before the numeral (unless a scope cue intervenes), otherwise
    the only entity the sentence names, otherwise the entities of the items it cites, otherwise the scope."""
    from ..explain.verify import tags_in, strip_ids
    scope_f, ents = truth
    bykey = {k: f for _, f, k in ents}
    ok = tot = 0
    sn = _n(scope_name)
    cue_words = [_n(c) for c in SCOPE_CUES] + ([sn] if sn else [])
    carry = None                                     # fields of the entity named last in preceding sentences
    for s in split_sents(norm_tags(text or "")):
        clean = strip_ids(norm_tags(s))
        low = " " + _n(clean) + " "
        named = [(names, f) for names, f, _ in ents if any(nm and (" " + nm + " ") in low for nm in names)]
        prev_carry = carry
        if named:
            carry = max(named, key=lambda z: max(low.rfind(" " + nm + " ") for nm in z[0] if nm))[1]
        tn = [n for n in typed_numbers(s, ids) if n["field"]]
        if not tn:
            continue
        for n in tn:
            tot += 1
            # entity attributed right after the numeral ("... of $129,711 from vendor X")
            post_txt = " " + _n(clean[n["span"][1]:n["span"][1] + 45]) + " "
            post = [f for names, f in named if any(nm and re.search(r"\b(from|for|at|by|to|with|of|in)\b[^.;,]{0,12} "
                                                                     + re.escape(nm) + " ", post_txt) for nm in names)]
            pre = " " + _n(clean[:n["span"][0]]) + " "
            best, bpos, near = None, -1, []
            last = []
            for names, f in named:
                p = max((pre.rfind(" " + nm + " ") for nm in names if nm), default=-1)
                if p >= 0:
                    last.append((p, f))
                if p > bpos:
                    best, bpos = f, p
            # a leaf written as "vendor / account" names two entities for one claim: accept both
            near = [f for p, f in last if p >= bpos - 45]
            pre_c = re.sub(r" of (the )?total ", " of share ", pre)      # "x% of the total variance" is not a subject
            spos = max((pre_c.rfind(" " + c.strip() + " ") for c in cue_words if c.strip()), default=-1)
            if best is not None and spos <= bpos:
                pools = [fvals(f, n["field"]) for f in near]
            elif best is not None:                   # scope cue after the entity: the scope or that entity's total
                pools = [fvals(scope_f, n["field"])] + [fvals(f, n["field"]) for f in near]
            elif spos >= 0:                          # scope cue, no entity named before it in this sentence
                pools = [fvals(scope_f, n["field"])] + ([fvals(prev_carry, n["field"])] if prev_carry else [])
            elif len(named) == 1:                    # the only entity named, or one the sentence cites
                cited = [bykey[k] for t in tags_in(s) for k in (cite_keys or {}).get(t, []) if k in bykey]
                pools = [fvals(named[0][1], n["field"])] + [fvals(f, n["field"]) for f in cited]
            else:
                cited = [bykey[k] for t in tags_in(s) for k in (cite_keys or {}).get(t, []) if k in bykey]
                pools = [fvals(f, n["field"]) for f in cited] + [fvals(scope_f, n["field"])] + \
                        [fvals(f, n["field"]) for _, f in named]
            pools += [fvals(f, n["field"]) for f in post]
            ok += any(matches(n, p) for p in pools)
    return ok, tot
