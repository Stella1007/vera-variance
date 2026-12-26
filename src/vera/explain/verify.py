"""Claim-level verification and repair of generated variance explanations.

Numbers are parsed with their rounding precision; a number is *supported* when it lies within
its rounding tolerance of an admissible value.  In pointer-grounded mode the admissible set
for a sentence is restricted to the evidence items it cites ([E#], [T#]); direction words are
checked against the accounting sign convention of the cited driver; uncited material drivers
are completed from the evidence card.
"""
from __future__ import annotations
import re
import numpy as np
from ..evidence.card import money, TYPE_LABEL
from ..attribution.identities import direction_label

NUM = re.compile(r"(?P<cur>\$|£|€|GBP\s?|USD\s?)?(?P<num>-?\d(?:[\d,]*\d)?(?:\.\d+)?)\s?"
                 r"(?P<mag>million|thousand|billion|bn|mn|[kKmM](?![a-zA-Z]))?\s?(?P<pct>%|percent)?")
TAG = re.compile(r"\[(?:[ET]\d{1,2})(?:\s*,\s*[ET]\d{1,2})*\]")
DATE = re.compile(r"\b(19|20)\d\d-\d\d-\d\d\b|\bFY\s?\d{2,4}\b|\b(19|20)\d\d\b(?!\s?%)|\bQ[1-4]\b")
MAG = {"k": 1e3, "K": 1e3, "thousand": 1e3, "m": 1e6, "M": 1e6, "million": 1e6, "mn": 1e6, "bn": 1e9, "billion": 1e9}
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\(\"'])")


def norm_tags(text):
    text = re.sub(r"[\[\(]\s*([ET]\d{1,2})\s*[\]\)]", r"[\1]", text)
    text = re.sub(r"\[([ET]\d{1,2})\s*,\s*([ET]\d{1,2})\]", r"[\1][\2]", text)
    return text


def tags_in(s):
    return re.findall(r"\[([ET]\d{1,2})\]", s)


_ABBR = re.compile(r"\b(DEPT|Dept|INC|Inc|CO|Co|CORP|Corp|LTD|Ltd|LLC|ST|St|NO|No|VS|vs|MR|Mr|MS|Ms|DR|Dr|JR|Jr|SR|Sr|U\.S|e\.g|i\.e|approx|Approx)\.")


def split_sents(text):
    text = text.replace("**", "").replace("__", "")
    text = _ABBR.sub(lambda m: m.group(1) + "\u2024", text)      # protect abbreviations from splitting
    text = re.sub(r"(^|\n)\s*(?:\d{1,2}[.)]|[-*\u2022])\s+", "\n", text)   # list items -> own sentences
    out = []
    for block in text.split("\n"):
        block = block.strip()
        if block:
            out += [x.strip().replace("\u2024", ".") for x in SENT.split(block) if x.strip()]
    return out


_IDCACHE = {}


def _idset(id_strings):
    key = id(id_strings)
    if key not in _IDCACHE:
        _IDCACHE[key] = {str(x).replace(",", "") for x in id_strings}
    return _IDCACHE[key]


def strip_ids(s):
    s = TAG.sub(" ", norm_tags(s))
    s = re.sub(r"\[[ET]\d{1,2}\]", " ", s)
    return DATE.sub(" ", s)


def parse_numbers(s, id_strings=()):
    out = []
    ids = _idset(id_strings) if id_strings else set()
    clean = strip_ids(s)
    for m in NUM.finditer(clean):
        raw = m.group("num")
        try:
            x = float(raw.replace(",", ""))
        except ValueError:
            continue
        cur, mag, p = m.group("cur"), m.group("mag"), m.group("pct")
        st, en = m.span("num")
        if st > 0 and (clean[st - 1].isalnum() or clean[st - 1] in "#/-") and not cur:
            continue                      # part of an identifier such as INV123 or C14911
        if en < len(clean) and clean[en].isalpha() and not mag and not p and not cur:
            continue                      # identifier with a letter suffix, such as stock code 84313B
        if not cur and not p and not mag and raw.replace(",", "") in ids:
            continue                      # document / invoice / customer / stock identifiers
        dec = len(raw.split(".")[1]) if "." in raw else 0
        mult = MAG.get(mag, 1.0) if mag else 1.0
        if not cur and not p and not mag and abs(x) < 10:
            continue                      # small counts / ordinals
        val = x * mult
        unit = (10 ** -dec) * mult
        is_pct = bool(p)
        tol = max(0.5 * unit, 0.06 if is_pct else 0.005 * abs(val))
        out.append(dict(val=val, tol=tol, pct=is_pct, raw=m.group(0).strip(), span=m.span()))
    return out


class ValueSet:
    def __init__(self, values, pct_values):
        self.v = np.unique(np.asarray([x for x in values if np.isfinite(x)], float))
        self.p = np.unique(np.asarray([x for x in pct_values if np.isfinite(x)], float))

    def supports(self, n):
        arr = self.p if n["pct"] else self.v
        if not len(arr):
            return False
        i = np.searchsorted(arr, n["val"] - n["tol"])
        return i < len(arr) and arr[i] <= n["val"] + n["tol"]


# ------------------------------------------------------------------------ direction cues
OVER = ["over budget", "over plan", "overspen", "overrun", "exceed", "above budget", "above plan",
        "higher than budget", "higher than plan", "higher than planned", "higher than budgeted",
        "more than budgeted", "outperform", "ahead of plan", "surpass"]
UNDER = ["under budget", "under plan", "underspen", "below budget", "below plan", "lower than budget",
         "lower than plan", "lower than planned", "lower than budgeted", "less than budgeted", "shortfall",
         "short of", "fell short", "missed", "behind plan", "savings"]
UNFAV = ["unfavorable", "unfavourable", "adverse"]
FAV = ["favorable", "favourable"]
SWAP = {"over budget": "under budget", "under budget": "over budget", "over plan": "under plan",
        "under plan": "over plan", "above budget": "below budget", "below budget": "above budget",
        "above plan": "below plan", "below plan": "above plan", "exceeded": "fell below", "exceeds": "falls below",
        "exceed": "fall below", "unfavorable": "favorable", "unfavourable": "favourable", "favorable": "unfavorable",
        "favourable": "unfavourable", "adverse": "favorable", "overspent": "underspent", "underspent": "overspent",
        "overspend": "underspend", "underspend": "overspend", "shortfall": "surplus", "savings": "overrun",
        "higher than": "lower than", "lower than": "higher than"}


def first_cue(s, kind):
    """Return +1 if the text claims actual>budget, -1 if actual<budget, 0 if no cue (first cue wins)."""
    low = s.lower()
    best = (10 ** 9, 0, None)
    for cues, sgn in ((OVER, 1), (UNDER, -1)):
        for c in cues:
            i = low.find(c)
            if 0 <= i < best[0]:
                best = (i, sgn, c)
    fav_sign = -1 if kind == "expense" else 1
    for c in UNFAV:
        i = low.find(c)
        if 0 <= i < best[0]:
            best = (i, -fav_sign, c)
    for c in FAV:
        i = low.find(c)
        if 0 <= i < best[0] and not low[max(0, i - 2):i].endswith("un"):
            best = (i, fav_sign, c)
    return best[1], best[2]


def fix_direction(s, kind, true_sign):
    sgn, cue = first_cue(s, kind)
    if sgn == 0 or sgn == true_sign:
        return s, False
    low = s.lower()
    for k in sorted(SWAP, key=len, reverse=True):
        i = low.find(k)
        if i >= 0 and (cue is None or k.startswith(cue[:4]) or cue.startswith(k[:4])):
            return s[:i] + SWAP[k] + s[i + len(k):], True
    return s, False


# ----------------------------------------------------------------------------- repair
def fmt_like(n, x, cur):
    if n["pct"]:
        return f"{abs(x):.1f}%"
    return money(abs(x), cur)


def fmt_field(n, x, cur, field=None):
    if n["pct"]:
        return f"{abs(x):.1f}%"
    if field == "price":
        return f"{cur}{abs(x):.2f}"
    return money(abs(x), cur)


SCOPE_RE = re.compile(r"(?<!of the )(?<!of )\b(total|overall|in aggregate|scope-level|the scope)\b")


def entity_patterns(entity_names):
    """Unambiguous surface names of each driver's entity (names shared by several drivers are dropped)."""
    cnt = {}
    for k, names in entity_names.items():
        for nm in set(x.lower() for x in names if x and len(x) >= 3):
            cnt[nm] = cnt.get(nm, 0) + 1
    return [(re.compile(r"(?<![\w])" + re.escape(nm) + r"(?![\w])"), k)
            for k, names in entity_names.items() for nm in set(x.lower() for x in names if x and len(x) >= 3)
            if cnt[nm] == 1]


def name_patterns(entity_names=None, id_strings=()):
    """Entity and counterparty names that contain digits (e.g. "21212 PACK OF 72 ...", "412 BLVD OF ALLIES")."""
    names = {x for v in (entity_names or {}).values() for x in v if x and re.search(r"\d", x) and len(x) >= 4}
    names |= {x for x in id_strings if x and " " in x and re.search(r"\d", x) and len(x) >= 6}
    return [re.compile(re.escape(nm), re.I) for nm in sorted(names, key=len, reverse=True)]


def mask_names(s, pats):
    """Replace the digits of entity names (e.g. "PACK OF 72 ...", "412 BLVD") so that they are not read as claims."""
    for p in pats:
        s = p.sub(lambda m: re.sub(r"\d", "N", m.group(0)), s)
    return s


def replace_nth(s, old, new, k):
    """Replace the k-th (0-based) occurrence of old in s (the last one if fewer occur)."""
    pos, start = [], 0
    while True:
        i = s.find(old, start)
        if i < 0:
            break
        pos.append(i); start = i + 1
    if not pos:
        return s
    i = pos[min(k, len(pos) - 1)]
    return s[:i] + new + s[i + len(old):]


POST_RE = re.compile(r"^[^.;]{0,30}\b(from|for|at|by|to|with|of|in)\b[^.;,]{0,12}$")


def ambiguous_patterns(entity_names):
    """Surface names shared by several drivers, with the set of drivers they may refer to."""
    own = {}
    for k, names in entity_names.items():
        for nm in set(x.lower() for x in names if x and len(x) >= 3):
            own.setdefault(nm, set()).add(k)
    return [(re.compile(r"(?<![\w])" + re.escape(nm) + r"(?![\w])"), ks) for nm, ks in own.items() if len(ks) > 1]


def mentions(low, pats):
    out = []
    for p, k in pats:
        out += [(m.start(), k) for m in p.finditer(low)]
    return sorted(out)


def _verify_once(text, scope, T, drivers, card_vals, ev_driver, id_strings, entity_names, mode="full",
                 entity_display=None, card_f=None, complete=True, strict=False):
    """mode='full': pointer-scoped verification + direction rules + coverage completion.
       mode='global': global numeric check only (sentences with unsupported numbers are dropped)."""
    cur = scope.currency
    stats = dict(num_ok=0, num_cite_fix=0, field_fix=0, entity_fix=0, num_snap=0, sent_drop=0, dir_fix=0, cov_add=0,
                 tag_add=0, total_add=0, ent_add=0)
    name_pat = name_patterns(entity_names, id_strings)
    ent_pat = entity_patterns(entity_names or {})
    amb_pat = ambiguous_patterns(entity_names or {})

    def ent_items(k):
        return ["E0"] if k == 0 else [f"E{k}"] + [t for t, e in ev_driver.items() if e == f"E{k}"]
    text = norm_tags(text or "")
    valid = set(card_vals)
    sents = []
    raw_sents = split_sents(text)
    if raw_sents and text.rstrip()[-1:] not in ".!?":
        raw_sents = raw_sents[:-1]            # truncated final fragment (generation stopped mid-sentence)
        stats["sent_drop"] += 1
    all_vals = ValueSet([v for vs in card_vals.values() for v in vs], [v for vs in card_vals.values() for v in vs])
    carry = None                              # entity named last in the preceding sentences
    for s in raw_sents:
        for t in tags_in(s):
            if t not in valid:
                s = s.replace(f"[{t}]", "")
        cited = [t for t in tags_in(s) if t in valid]
        drop = False
        if mode == "global":
            for n in parse_numbers(s, id_strings):
                if all_vals.supports(n):
                    stats["num_ok"] += 1
                else:
                    drop = True
        else:
            # accounting-semantic check: each numeral is a claim (entity, field, value) and must match the
            # stated field of a cited evidence item that belongs to the claim's entity
            from ..explain.claims import typed_numbers, matches, fvals, has_field
            scope_ids = list(dict.fromkeys(cited))
            order = list(card_vals.keys())
            s_mask = mask_names(s, name_pat)               # digits inside entity names are not claims (same length)
            clean = strip_ids(norm_tags(s)).lower()
            ment = mentions(clean, ent_pat)
            amb_ment = [(m.start(), ks) for p, ks in amb_pat for m in p.finditer(clean)]
            scope_pos = [m.start() for m in SCOPE_RE.finditer(clean)]
            cited_drv = sorted({int(t[1:]) for t in scope_ids if t.startswith("E") and t != "E0"} |
                               {int(ev_driver[t][1:]) for t in scope_ids if t in ev_driver})

            def claim_entity(pos):
                pre = [(p, k) for p, k in ment if p < pos]
                sp = [p for p in scope_pos if p < pos]
                if pre:
                    p, k = pre[-1]
                    return 0 if sp and sp[-1] > p else k
                if sp:
                    return 0
                ks = sorted({k for _, k in ment})
                if len(ks) == 1:
                    return ks[0]
                if len(cited_drv) == 1 and "E0" not in scope_ids:
                    return cited_drv[0]
                return 0 if scope_ids == ["E0"] else None

            clean_o = strip_ids(norm_tags(s_mask))
            for n in sorted(typed_numbers(s_mask, id_strings), key=lambda z: -z["span"][0]):
                occ = clean_o[:n["span"][0]].count(n["raw"])          # which occurrence of the numeral this is
                f = n["field"] if card_f else None
                if f and not any(has_field(card_f.get(t, {}), f) for t in order):
                    f = None                       # field not represented on this card: value-level check
                k = claim_entity(n["span"][0]) if card_f else None
                own = ent_items(k) if k is not None else order
                # a scope cue in a sentence that names no entity may still refer to the entity of the preceding
                # sentence ("This results in a total favourable variance of ..."): accept either referent
                pre_m = [kk for p, kk in ment if p < n["span"][0]]
                alt = (pre_m[-1] if pre_m else carry) if k == 0 else None
                acc = own + (ent_items(alt) if alt else [])
                # an entity attributed right after the numeral ("... of $129,711 from vendor X") is also a referent
                post = next((kk for p, kk in ment if n["span"][1] <= p <= n["span"][1] + 45
                             and POST_RE.search(clean[n["span"][1]:p])), None)
                if post is not None and k is not None:
                    acc = acc + [t for t in ent_items(post) if t not in acc]
                if not pre_m and k is not None:          # no entity named before the numeral: any cited driver
                    for kk in cited_drv:
                        acc = acc + [t for t in ent_items(kk) if t not in acc]
                # a name shared by several drivers, named after the last unambiguous mention: any of them
                last_u = max([p for p, _ in ment if p < n["span"][0]], default=-1)
                for p_, ks_ in amb_ment:
                    if last_u < p_ < n["span"][0]:
                        for kk in ks_:
                            acc = acc + [t for t in ent_items(kk) if t not in acc]
                pool_ids = [t for t in scope_ids if t in acc]

                def ok_in(ids):
                    if f:
                        return any(has_field(card_f.get(t, {}), f) and matches(n, fvals(card_f[t], f)) for t in ids)
                    return any(ValueSet(card_vals[t], card_vals[t]).supports(n) for t in ids)

                if ok_in(pool_ids):
                    stats["num_ok"] += 1; continue
                if strict:                      # final re-verification: no repair, the sentence is removed
                    drop = True; break
                # (1) citation repair: an uncited item of the claim's entity carries the value in this field
                hit = next((t for t in acc if ok_in([t])), None)
                if hit is not None:
                    if f"[{hit}]" not in s:
                        s = s.rstrip(". ") + f" [{hit}]."
                    if hit not in scope_ids:
                        scope_ids.append(hit)
                    stats["num_cite_fix"] += 1; continue
                if f:
                    anyf = lambda t: any(matches(n, v) for v in card_f.get(t, {}).values())
                    # (2) field repair: the value is another field of the entity's own item
                    src = [t for t in own if anyf(t) and f in card_f.get(t, {})]
                    # (3) entity repair: the value belongs to another entity; restate the claimed entity's field
                    other = [t for t in order if t not in acc and anyf(t)]
                    tgt = src or ([t for t in own if f in card_f.get(t, {})] if other else [])
                    if tgt and n["raw"] in s:
                        t = tgt[0]
                        new_raw = fmt_field(n, card_f[t][f][0], cur, f)
                        stats.setdefault("log", []).append(("field" if src else "entity", f, k, n["raw"], new_raw, s[:160]))
                        s = replace_nth(s, n["raw"], new_raw, occ)
                        if f"[{t}]" not in s:
                            s = s.rstrip(". ") + f" [{t}]."
                        stats["field_fix" if src else "entity_fix"] += 1; continue
                # (4) rounding repair: nearest admissible value of the entity's own items (<= 30% away)
                if f:
                    cands = [(abs(v), t) for t in own if has_field(card_f.get(t, {}), f) for v in fvals(card_f[t], f)
                             if np.isfinite(v)]
                else:
                    cands = [(abs(v), t) for t in (pool_ids or own) for v in card_vals.get(t, []) if np.isfinite(v)]
                if cands:
                    c, t = min(cands, key=lambda z: abs(z[0] - abs(n["val"])))
                    if abs(c - abs(n["val"])) <= 0.3 * max(c, 1e-9) and (n["pct"] or c >= 10) and n["raw"] in s:
                        new_raw = fmt_field(n, c, cur, f)
                        stats.setdefault("log", []).append(("round", f, k, n["raw"], new_raw, s[:160]))
                        s = replace_nth(s, n["raw"], new_raw, occ)
                        if f"[{t}]" not in s:
                            s = s.rstrip(". ") + f" [{t}]."
                        stats["num_snap"] += 1; continue
                drop = True
            # direction rule, per entity: the first direction cue after each driver mention must agree with
            # that driver's sign; text before the first mention is checked against the scope total
            if not drop:
                low = s.lower()
                ms = mentions(low, ent_pat)
                if not ms:
                    dt = sorted({int(t[1:]) for t in tags_in(s) if t.startswith("E")})
                    if len(dt) <= 1:
                        kk = dt[0] if dt else 0
                        g = T["V"] if kk == 0 else drivers[kk - 1]["g"]
                        s2, ch = fix_direction(s, scope.kind, int(np.sign(g)))
                        if ch and strict:
                            drop = True
                        elif ch:
                            s = s2; stats["dir_fix"] += 1
                else:
                    first = {}
                    for p, kk in ms:
                        first.setdefault(kk, p)
                    cuts = sorted((p, kk) for kk, p in first.items())
                    segs = [(0, cuts[0][0], 0 if ("E0" in tags_in(s) or SCOPE_RE.search(low[:cuts[0][0]])) else None)]
                    segs += [(p, cuts[i + 1][0] if i + 1 < len(cuts) else len(s), kk) for i, (p, kk) in enumerate(cuts)]
                    out_s = ""
                    for i_, (st_, en_, kk) in enumerate(segs):
                        seg = s[st_:en_]
                        if kk is not None:
                            g = T["V"] if kk == 0 else drivers[kk - 1]["g"]
                            seg2, ch = fix_direction(seg, scope.kind, int(np.sign(g)))
                            if ch and i_ + 1 < len(segs):
                                nxt = segs[i_ + 1][2]
                                sgn, cue = first_cue(seg, scope.kind)
                                cpos = seg.lower().find(cue) if cue else -1
                                if nxt and cpos >= 0 and len(seg) - cpos <= 60 and \
                                        sgn == int(np.sign(drivers[nxt - 1]["g"])):
                                    ch = False             # the cue introduces the next entity's claim
                            if ch and strict:
                                drop = True
                            elif ch:
                                seg = seg2; stats["dir_fix"] += 1
                        out_s += seg
                    s = out_s
        if drop:
            stats["sent_drop"] += 1
            continue
        if mode != "global" and ment:          # the preceding-sentence referent comes from kept sentences only
            carry = ment[-1][1]
        sents.append(s)
    if mode == "global" or strict:
        return " ".join(sents), stats
    # entity-tag repair
    for i, s in enumerate(sents):
        if any(t.startswith("E") for t in tags_in(s)):
            continue
        low = s.lower()
        for k, names in entity_names.items():
            if any(nm and nm.lower() in low for nm in names):
                sents[i] = s.rstrip(". ") + f" [E{k}]."; stats["tag_add"] += 1; break
    # entity disclosure: the first sentence citing a driver must name the driver's entity
    if entity_display:
        for k, names in entity_names.items():
            for i, s in enumerate(sents):
                if f"[E{k}]" not in s:
                    continue
                low = s.lower()
                def _has(v):
                    al = [v]
                    if v.startswith("C") and v[1:].isdigit():
                        al.append(v[1:])
                    elif " " in v:
                        al.append(v.split(" ", 1)[1])
                    return any(a.lower() in low for a in al)
                req = [v for v in (entity_display.get(k) or "").split(" / ") if v]
                if req and not all(_has(v) for v in req):
                    j = s.index(f"[E{k}]")
                    sents[i] = s[:j].rstrip() + f" ({entity_display[k]}) " + s[j:]
                    stats["ent_add"] += 1
                break
    # citation expansion: a driver citation is linked to its supporting postings
    for i, s in enumerate(sents):
        tg = tags_in(s)
        if any(t.startswith("T") for t in tg):
            continue
        add = []
        for t in tg:
            if t.startswith("E") and t != "E0":
                add += [e for e, d in ev_driver.items() if d == t][:2]
        add = list(dict.fromkeys(add))
        if add:
            sents[i] = s.rstrip(". ") + "".join(f"[{a}]" for a in add) + "."
            stats["tag_add"] += 1
    if not complete:                      # question-answering mode: no format completion
        return " ".join(sents), stats
    body = " ".join(sents)
    # total-variance statement
    tot_ok = any(abs(n["val"] - abs(T["V"])) <= n["tol"] for n in parse_numbers(body, id_strings) if not n["pct"])
    what = "spending" if scope.kind == "expense" else "revenue"
    if not tot_ok:
        sents.insert(0, f"Actual {what} of {money(T['A'], cur)} against a budget of {money(T['B'], cur)} gives a "
                        f"variance of {money(T['V'], cur)} ({direction_label(scope.kind, T['V'])}) [E0].")
        stats["total_add"] += 1
    # coverage completion for material drivers
    tot_abs = sum(abs(d["g"]) for d in drivers) or 1.0
    body = " ".join(sents)
    for k, d in enumerate(drivers[:3], 1):
        if abs(d["g"]) < 0.15 * tot_abs or f"[E{k}]" in body:
            continue
        ent = (entity_display or {}).get(k) or " / ".join(str(v) for v in d["values"].values())
        ev = [t for t, e in ev_driver.items() if e == f"E{k}"][:2]
        lab = TYPE_LABEL.get(d.get("type", "UNTYPED"), "")
        sents.append(f"{ent} contributed {money(d['g'], cur)} ({direction_label(scope.kind, d['g'])})"
                     + (f", driven by {lab}" if lab else "") + f" [E{k}]" + "".join(f"[{t}]" for t in ev) + ".")
        stats["cov_add"] += 1
    return " ".join(sents), stats


def verify_repair(text, scope, T, drivers, card_vals, ev_driver, id_strings, entity_names, mode="full",
                  entity_display=None, card_f=None, complete=True, final_check=True):
    """Algorithm 2: claim-level checks and repairs, followed by a global re-verification of the final text in which
    every sentence is re-parsed and must satisfy all checks without repair (violating sentences are removed)."""
    out, st = _verify_once(text, scope, T, drivers, card_vals, ev_driver, id_strings, entity_names, mode=mode,
                           entity_display=entity_display, card_f=card_f, complete=complete)
    if mode == "global" or not final_check:
        return out, st
    chk, st2 = _verify_once(out, scope, T, drivers, card_vals, ev_driver, id_strings, entity_names, mode=mode,
                            entity_display=entity_display, card_f=card_f, complete=False, strict=True)
    st["final_drop"] = st2["sent_drop"]
    return chk, st
