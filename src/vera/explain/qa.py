"""Question-adaptive explanation: five analyst intents, canonical and paraphrased questions, a
question-adaptive template baseline (oracle or keyword routing) and intent-specific scores computed from
the ledger and the injected ground truth."""
from __future__ import annotations
import re
import numpy as np
from ..evidence.card import money, TYPE_LABEL
from ..attribution.identities import direction_label, aggregate
from ..explain.template import render_template, CAUTIOUS

INTENTS = ["overall", "contributors", "duplicates", "offsets", "priority"]


def scope_label(s):
    import calendar
    import re as _re
    m = _re.fullmatch(r"(\d{4})-(\d{2})", str(s.period))
    if not m:
        return f"{s.name} in {s.period}"
    return f"{s.name} in {calendar.month_name[int(m.group(2))]} {m.group(1)}"


def questions(s):
    S, exp = scope_label(s), s.kind == "expense"
    who = "vendors" if exp else "customers"
    return {
        "overall": [f"What caused the overall budget variance of {S}?",
                    f"Why is {S} off budget?",
                    f"Walk me through what moved {S} away from its budget."],
        "contributors": [f"Which {who} contributed most to {'overspending' if exp else 'the revenue shortfall'} in {S}?",
                         (f"Which suppliers pushed {S} over budget?" if exp else f"Which customers pulled {S} below plan?"),
                         (f"Who is responsible for most of the overrun in {S}?" if exp else
                          f"Whose purchases fell furthest short of plan in {S}?")],
        "duplicates": [f"Are there any potentially duplicated {'payments' if exp else 'invoices'} in {S}?",
                       (f"Was any vendor paid twice in {S}?" if exp else f"Was any order invoiced twice in {S}?"),
                       f"Is there evidence that the same {'invoice' if exp else 'order'} was recorded more than once in {S}?"],
        "offsets": [f"Which favourable variances offset the unfavourable ones in {S}?",
                    (f"What savings partly compensated for the overruns in {S}?" if exp else
                     f"What gains partly compensated for the shortfalls in {S}?"),
                    f"Where did {S} come out better than planned?"],
        "priority": [f"Which {'spending' if exp else 'sales'} items should management investigate first in {S}?",
                     f"Which item should be reviewed first in {S}?",
                     f"If you were the controller, what would you look into before closing the books for {S}?"],
    }


ROUTES = [("duplicates", r"duplicat|twice|double"), ("offsets", r"offset|favou?rable|savings?|under budget|compensat"),
          ("priority", r"investigat|priorit|first|urgent"), ("contributors", r"vendor|supplier|customer|contribut")]


def route(q):
    """Keyword router of the question-adaptive template (designed on the canonical wording plus synonyms)."""
    ql = q.lower()
    for intent, pat in ROUTES:
        if re.search(pat, ql):
            return intent
    return "overall"


def unfav(kind, g):
    return (g > 0) if kind == "expense" else (g < 0)


def _evid(ev_driver, k, n=2):
    return "".join(f"[{t}]" for t in [t for t, e in ev_driver.items() if e == f"E{k}"][:n])


def template_answer(intent, P, drivers, ev_driver, entity_display):
    """Question-adaptive template: renders the intent-specific slots of the same evidence card."""
    s, T = P["scope"], P["T"]
    cur = s.currency
    ent = lambda k: entity_display.get(k) or " / ".join(map(str, drivers[k - 1]["values"].values()))
    share = lambda d: 100 * d["g"] / T["V"] if abs(T["V"]) > 1e-9 else 0.0
    if intent == "overall":
        return render_template(P, drivers, ev_driver, entity_display)
    if intent in ("contributors", "offsets"):
        want_unfav = intent == "contributors"
        ks = [k for k, d in enumerate(drivers, 1) if unfav(s.kind, d["g"]) == want_unfav][:3]
        if not ks:
            return ("No driver on the evidence card is " + ("unfavourable" if want_unfav else "favourable") + " [E0].")
        parts = [f"{ent(k)} ({money(drivers[k - 1]['g'], cur)}, {direction_label(s.kind, drivers[k - 1]['g'])}; "
                 f"{abs(share(drivers[k - 1])):.1f}% of the total variance) [E{k}]{_evid(ev_driver, k)}" for k in ks]
        head = ("The largest unfavourable contributors are " if want_unfav else
                "The favourable variances that offset the total are ")
        return head + "; ".join(parts) + "."
    if intent == "duplicates":
        ks = [k for k, d in enumerate(drivers, 1)
              if d.get("type") == "DUPLICATE" or any(r == "DUPLICATE" for r, _ in d.get("flags", []))]
        if not ks:
            return "The duplicate-payment test flags no duplicate postings among the main drivers [E0]."
        return " ".join(f"The duplicate test flags possible duplicate postings at {ent(k)}, which contributed "
                        f"{money(drivers[k - 1]['g'], cur)} [E{k}]{_evid(ev_driver, k)}." for k in ks[:3])
    # priority: control findings first (by specificity), then by absolute contribution
    spec = {"DUPLICATE": 0, "MISPOST": 1, "ONE_OFF": 2}
    def key(kd):
        k, d = kd
        labs = [d.get("type")] + [r for r, _ in d.get("flags", [])]
        return (min([spec.get(l, 9) for l in labs]), -abs(d["g"]))
    order = [k for k, _ in sorted(enumerate(drivers, 1), key=key)][:2]
    out = []
    for i, k in enumerate(order):
        d = drivers[k - 1]
        lab = CAUTIOUS.get(d.get("type"), TYPE_LABEL.get(d.get("type", "UNTYPED"), ""))
        out.append(f"{'Management should first review' if i == 0 else 'It should then review'} {ent(k)} "
                   f"({money(d['g'], cur)}, {direction_label(s.kind, d['g'])}" + (f"; {lab}" if lab else "") +
                   f") [E{k}]{_evid(ev_driver, k)}.")
    return " ".join(out)


# ------------------------------------------------------------------------------- scoring
def _n(x):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(x).lower()).split())


def _names(dim, e):
    es = str(e)
    if dim == "customer":
        return [es.lower(), es[1:]]
    if dim == "product":
        code, _, desc = es.partition(" ")
        return ([_n(desc)] if len(_n(desc)) >= 6 else []) + [code.lower()]
    ne = _n(es)
    return [" ".join(ne.split()[:3])] if len(ne) >= 5 else []


def named_order(text, s, L):
    """Counterparties and budget lines named in the text, in order of first mention."""
    low = " " + _n(text) + " "
    found = []
    for dim in s.dims:
        for e in L[dim].unique():
            if e == "<UNALLOCATED>":
                continue
            pos = [low.find(" " + nm + " ") for nm in _names(dim, e) if nm]
            pos = [p for p in pos if p >= 0]
            if pos:
                found.append((min(pos), dim, e))
    return sorted(found)


DUP_CUE = re.compile(r"duplicat|paid twice|invoiced twice|twice|double|more than once|same invoice")
NEG = re.compile(r"\b(no|not|none|neither|nor|without|never)\b")


TEST_NAME = re.compile(r"duplicate(-| )?(payment )?(control )?test")


def asserts_duplicate(text):
    for sent in re.split(r"(?<=[.!?])\s+", text or ""):
        low = TEST_NAME.sub("control test", sent.lower())      # the name of the test is not an assertion
        for m in DUP_CUE.finditer(low):
            pre = low[max(0, m.start() - 60):m.start()]
            if not NEG.search(pre):
                return True
    return False


def qa_score(intent, text, P, gold, metrics, natural_dup):
    """Intent-specific score in [0, 1] (None when the task is not scorable for the intent)."""
    s, L = P["scope"], P["L"]
    d1 = s.dims[1]
    order = named_order(text or "", s, L)
    cps = [e for _, dim, e in order if dim == d1]
    if intent == "overall":
        return float(np.mean([metrics["tva"], metrics["dir"], metrics["dh"], metrics["typ"]]))
    if intent in ("contributors", "offsets"):
        ag = aggregate(L, d1).set_index(d1).V
        ag = ag[[i != "<UNALLOCATED>" for i in ag.index]]
        sel = ag[[unfav(s.kind, v) == (intent == "contributors") for v in ag.values]]
        G = list(sel.abs().sort_values(ascending=False).index[:3])
        if not G:
            return None
        top1 = float(G[0] in cps)
        rec = len(set(G) & set(cps)) / len(G)
        cons = (np.mean([unfav(s.kind, ag.get(e, 0.0)) == (intent == "contributors") for e in cps]) if cps else 0.0)
        return float(np.mean([top1, rec, cons]))
    if intent == "duplicates":
        if gold["type"] == "DUPLICATE":
            ok_ent = any(str(e) in gold["entities"] or str(e)[1:] in gold["entities"] for e in cps)
            return 1.0 if asserts_duplicate(text) and ok_ent else (0.5 if asserts_duplicate(text) else 0.0)
        if natural_dup:
            return None
        return 0.0 if asserts_duplicate(text) else 1.0
    # priority: the injected (anomalous) driver should be named, and named first
    ents = [e for _, _, e in order]
    gold_e = lambda e: str(e) in gold["entities"] or (str(e)[1:] in gold["entities"])
    named = any(gold_e(e) for e in ents)
    first = bool(ents) and gold_e(ents[0])
    return float(np.mean([named, first]))


# ------------------------------------------------------------- question-conditioned evidence views
INTENT_DEF = (
    "overall: why the total budget variance arose\n"
    "contributors: which vendors, customers or items caused the unfavourable part of the variance\n"
    "duplicates: whether any payment or invoice was recorded more than once\n"
    "offsets: which favourable variances or savings compensated for unfavourable ones\n"
    "priority: which items should be reviewed or investigated first")


def parse_intent(text):
    """First category name in the parser's output (overall if none)."""
    low = (text or "").lower()
    hits = [(low.find(it), it) for it in INTENTS if it in low]
    return min(hits)[1] if hits else "overall"


def dev_questions(s):
    """Development phrasings, disjoint from the evaluation phrasings of questions(); used only to design the
    intent parser and the keyword router."""
    S, exp = scope_label(s), s.kind == "expense"
    who = "vendors" if exp else "customers"
    return {
        "overall": [f"Explain the budget deviation of {S}.", f"What drove the variance in {S}?",
                    f"Give me the story behind the result of {S} against budget.",
                    f"How did {S} end up where it did relative to plan?"],
        "contributors": [f"Which counterparties drove the unfavourable variance in {S}?",
                         f"Name the {who} behind the {'overspend' if exp else 'shortfall'} in {S}.",
                         f"Where is the {'overspending' if exp else 'shortfall'} in {S} coming from?",
                         f"Who caused {S} to {'exceed its budget' if exp else 'miss its plan'}?"],
        "duplicates": [f"Do you see any double payments in {S}?", f"Could some invoices in {S} have been booked twice?",
                       f"Any repeated postings of the same bill in {S}?", f"Check {S} for duplicate entries."],
        "offsets": [f"What kept the variance of {S} from being larger?",
                    f"Which items in {S} were {'under budget' if exp else 'above plan'}?",
                    f"Were there any {'savings' if exp else 'gains'} in {S}?",
                    f"What partially cancelled out the {'overspend' if exp else 'shortfall'} in {S}?"],
        "priority": [f"What should the auditor look at first in {S}?", f"Where should I start my review of {S}?",
                     f"Which findings in {S} are most urgent?", f"Rank the items in {S} that need attention."],
    }


class _Generic:                      # placeholder scope for the in-prompt examples
    dataset, name, period, kind = "EXAMPLE", "Department X", "FY2020", "expense"


def intent_messages(q):
    """Prompt of the LLM intent parser: category definitions plus the canonical question of each category for a
    placeholder scope (the same wording the keyword router was designed on)."""
    ex = "\n".join(f"Question: {questions(_Generic)[it][0]}\nCategory: {it}" for it in INTENTS)
    return [{"role": "system", "content": "You route analysts' questions about a budget variance report."},
            {"role": "user", "content": f"Categories:\n{INTENT_DEF}\n\nExamples:\n{ex}\n\nQuestion: {q}\n"
                                        f"Answer with the one category that the question asks about."}]


def view_drivers(intent, kind, drivers):
    """Driver indices (1-based, card order kept) that the intent-specific view shows, and an answer-focus line."""
    K = list(range(1, len(drivers) + 1))
    g = lambda k: drivers[k - 1]["g"]
    if intent == "contributors":
        ks = sorted([k for k in K if unfav(kind, g(k))], key=lambda k: -abs(g(k)))
        return ks, ("Unfavourable drivers, largest first: " + ", ".join(f"E{k}" for k in ks) if ks else
                    "No driver on the card is unfavourable.")
    if intent == "offsets":
        ks = sorted([k for k in K if not unfav(kind, g(k))], key=lambda k: -abs(g(k)))
        return ks, ("Favourable drivers that offset unfavourable ones, largest first: " + ", ".join(f"E{k}" for k in ks)
                    if ks else "No driver on the card is favourable.")
    if intent == "duplicates":
        ks = [k for k in K if drivers[k - 1].get("type") == "DUPLICATE"
              or any(r == "DUPLICATE" for r, _ in drivers[k - 1].get("flags", []))]
        return ks, ("Duplicate-payment control test: possible duplicate postings at " + ", ".join(f"E{k}" for k in ks)
                    if ks else "Duplicate-payment control test: no driver on the card is flagged as a possible duplicate.")
    if intent == "priority":
        spec = {"DUPLICATE": 0, "MISPOST": 1, "ONE_OFF": 2}
        def key(k):
            d = drivers[k - 1]
            labs = [d.get("type")] + [r for r, _ in d.get("flags", [])]
            return (min([spec.get(l, 9) for l in labs]), -abs(d["g"]))
        ks = sorted(K, key=key)[:3]
        return ks, ("Review order (control-test findings first, then by size): " + ", ".join(f"E{k}" for k in ks))
    return K, ""


def facets_block(meta, kind):
    """Question-independent analysis facets: the deterministic answer to every analyst intent, written on the card."""
    drivers, disp = meta["drivers"], meta.get("entity_display") or {}
    name = lambda k: f"E{k} ({disp.get(k) or ' / '.join(map(str, drivers[k - 1]['values'].values()))})"
    lines = []
    for it, lab in (("contributors", None), ("offsets", None), ("duplicates", None), ("priority", None)):
        ks, focus = view_drivers(it, kind, drivers)
        head = {"contributors": "Unfavourable drivers, largest first",
                "offsets": "Favourable drivers that offset unfavourable ones, largest first",
                "duplicates": "Duplicate-payment control test, possible duplicate postings at",
                "priority": "Review order (control-test findings first, then by size)"}[it]
        if ks:
            lines.append(f"- {head}: " + ", ".join(name(k) for k in ks))
        else:
            lines.append(f"- {focus}")
    return "Analysis facets (computed from the ledger):\n" + "\n".join(lines)


def facet_prompt(msgs, meta, q, kind):
    """VERA's full evidence card plus the analysis facets; the LLM reads the question and answers from the facet
    and items it needs."""
    user = msgs[1]["content"]
    head, _, _ = user.rpartition("Question: ")
    body = head.rstrip().replace("\n\nSign convention", "\n" + facets_block(meta, kind) + "\n\nSign convention", 1)
    u2 = (body + f"\nQuestion: {q}\nAnswer exactly this question in at most 4 sentences, using the analysis facet "
          f"that matches it. Every sentence must cite the evidence items it uses with their tags, e.g. [E1][T3]. Copy "
          f"numbers exactly as written in the evidence; do not compute new numbers.")
    return [msgs[0], {"role": "user", "content": u2}]
