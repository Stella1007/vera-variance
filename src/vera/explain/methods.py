"""Explanation methods used in the paper: VERA, its ablations and the LLM baselines.

``prepare`` runs every deterministic stage once per scope; ``build`` returns the chat messages of one method and
``postprocess`` applies verification and repair where the method uses it. For everyday use prefer the
high-level :class:`vera.VERA` engine, which runs only what VERA itself needs."""
from __future__ import annotations
import re
import subprocess
import tempfile
from ..attribution.identities import build_leaves, direction_label
from ..attribution.controls import rule_flags
from ..attribution.tavs import tavs
from ..baselines.localisation import adtributor
from ..evidence.retrieval import esr, bm25_retrieve, rca_topamount, conditioned
from ..explain.claims import card_fields
from ..evidence.card import header, table_block, driver_block, txn_block, totals, card_values, money, pct
from ..explain.verify import verify_repair, norm_tags

SYS = ("You are a senior management accountant. You explain budget-versus-actual variances "
       "precisely and only from the data provided.")
RULES_TXT = ("Sign convention: variance = actual minus budget. For spending, actual above budget is "
             "unfavorable; for revenue, actual below plan is unfavorable.")

METHODS = ["Direct", "RAG-BM25", "RAG-Dense", "PAL", "RCA-LLM", "VA-NSF", "VERA", "VERA-Template", "VERA-PIPE",
           "VERA-noRules", "VERA-noESR", "VERA-noPointer", "VERA-noRepair"]
VERIFIED = ("VERA", "VERA-noRules", "VERA-noESR", "VERA-PIPE")


def prepare(task, affinity=None, dense=None, k=10):
    """``task`` is a Scope or a VarBench task dict with key "scope"."""
    s = task["scope"] if isinstance(task, dict) else task
    L = build_leaves(s)
    flags = rule_flags(s, affinity)
    T = totals(s, L)
    P = dict(scope=s, L=L, flags=flags, T=T, k=k)
    P["drv"] = tavs(s, L, flags)
    P["drv_untyped"] = tavs(s, L, None, use_types=False, use_rules=False)
    P["adt"] = adtributor(s, L)
    P["esr"] = esr(s, L, P["drv"], k=k)
    P["esr_untyped"] = esr(s, L, P["drv_untyped"], k=k, typed=False)
    P["pipe"] = conditioned(s, L, P["drv"], k=k, ranker="pipe", fill=False, flags=flags)
    P["bm25"] = bm25_retrieve(s, s.question, k)
    P["dense"] = dense.retrieve(s, s.question, k) if dense is not None else P["bm25"]
    P["rca_ev"] = rca_topamount(s, P["adt"], k)
    P["ids"] = identifier_strings(s)
    return P


def identifier_strings(s):
    """Identifiers that must not be read as numeric claims (documents, invoices, coded entity names)."""
    ids = set()
    for df in (s.cy, s.py):
        ids |= set(df.doc.astype(str)) | set(df.invoice.astype(str))
        if s.kind == "revenue":
            ids |= set(df.customer.str[1:]) | set(df.customer) | set(df["product"])
            ids |= set(df["product"].str.split(" ", n=1).str[0])
        else:
            ids |= {v for v in set(df.vendor) | set(df.account) if re.search(r"\d", v)}
    return sorted((i for i in ids if i and i != "nan"), key=len, reverse=True)


def _ev_rows(s, retrieved, idmap):
    cy = s.cy.set_index("txn_id"); py = s.py.set_index("txn_id")
    rows = {}
    for tag, tid in idmap.items():
        src = cy if tid in cy.index else py
        r = src.loc[tid]
        rows[tag] = {"amount": float(r.amount), "qty": float(r.qty), "price": float(r.get("price", r.amount))} \
            if s.kind == "revenue" else {"amount": float(r.amount)}
    return rows


def _entity_names(drivers, L=None, dims=None):
    """Surface names of each driver's entity; single-leaf elements also expose their counterparty."""
    out, disp = {}, {}
    for k, d in enumerate(drivers, 1):
        vals = [str(v) for v in d["values"].values()]
        if L is not None and d.get("kind") == "elem" and len(d.get("leaves", [])) == 1:
            row = L.iloc[d["leaves"][0]]
            vals = list(dict.fromkeys(vals + [str(row[dims[0]]), str(row[dims[1]])]))
        vals = [v for v in vals if v != "<UNALLOCATED>"]
        names = []
        for v in vals:
            names.append(v)
            if v.startswith("C") and v[1:].isdigit():
                names.append(v[1:])
            elif " " in v and v.split(" ", 1)[0].isalnum() and any(ch.isdigit() for ch in v.split(" ", 1)[0]):
                names.append(v.split(" ", 1)[1])
        out[k] = names
        disp[k] = " / ".join(vals)
    return out, disp


def build(method, P):
    """Return (messages, meta).  meta carries what post-processing and evaluation need."""
    s, T, L = P["scope"], P["T"], P["L"]
    q = s.question
    instr = ("Answer in at most 4 sentences. State the total variance and its direction, then the main "
             "drivers with amounts.")
    meta = dict(method=method, idmap={}, ev_driver={}, drivers=None, card_vals=None)
    if method == "Direct":
        ctx = header(s, T) + "\n" + table_block(s, L)
        user = f"{ctx}\n\n{RULES_TXT}\nQuestion: {q}\n{instr}"
    elif method in ("RAG-BM25", "RAG-Dense", "RCA-LLM"):
        ret = {"RAG-BM25": P["bm25"], "RAG-Dense": P["dense"], "RCA-LLM": P["rca_ev"]}[method]
        blk, idmap = txn_block(s, ret)
        meta["idmap"] = idmap
        extra = ""
        if method == "RCA-LLM":
            extra = "Root-cause analysis (Adtributor) located these drivers:\n" + \
                    driver_block(s, P["adt"], T, typed=False, tagged=False) + "\n"
        user = (f"{header(s, T)}\n{extra}Retrieved ledger transactions:\n{blk}\n\n{RULES_TXT}\nQuestion: {q}\n{instr} "
                f"Cite the transactions you rely on with their tags, e.g. [T2].")
    elif method == "PAL":
        cols = list(s.cy.columns.drop(["text"]))
        bcols = list(s.budget.columns)
        user = (f"{header(s, T)}\nPandas DataFrames are pre-loaded: `cy` (current-period ledger lines), `py` "
                f"(prior-period ledger lines) with columns {cols}, and `budget` with columns {bcols} "
                f"(budget at {s.dims[0]} level).\n{RULES_TXT}\nQuestion: {q}\nWrite Python code that computes the "
                f"variance analysis from these DataFrames and print()s a final explanation of at most 4 sentences "
                f"that states the total variance with its direction and the main drivers with amounts. "
                f"Return only one ```python``` code block.")
    else:
        typed = method != "VERA-noRules"
        drivers = P["drv"] if typed else P["drv_untyped"]
        ev = P["esr"] if typed else P["esr_untyped"]
        if method == "VERA-noESR":
            ev = P["bm25"]
        elif method == "VERA-PIPE":
            ev = P["pipe"]
        tagged = method != "VERA-noPointer"
        blk, idmap = txn_block(s, ev, tagged=tagged)
        ev_driver = {}
        for tag, r in zip([f"T{i}" for i in range(1, len(ev) + 1)], ev):
            if len(r) > 3 and tag in idmap:
                ev_driver[tag] = f"E{r[3] + 1}"
        e0 = ("[E0] " if tagged else "") + (f"Totals: budget {money(T['B'], s.currency)}, actual "
                                             f"{money(T['A'], s.currency)}, variance {money(T['V'], s.currency)} "
                                             f"({pct(T['pct'])} of budget"
                                             + (f", {direction_label(s.kind, T['V'])})" if typed else ")"))
        dblk = driver_block(s, drivers, T, typed=typed, tagged=tagged)
        evlab = "\n".join(f"{line}" + (f" (supports {ev_driver[f'T{i}']})" if f"T{i}" in ev_driver and tagged else "")
                          for i, line in enumerate(blk.split("\n"), 1)) if blk else ""
        cite = ("Every sentence must cite the evidence items it uses with their tags, e.g. [E1][T3]. Copy numbers "
                "exactly as written in the evidence; do not compute new numbers." if tagged else
                "Copy numbers exactly as written in the evidence; do not compute new numbers.")
        user = (f"Scope: {s.name}, {s.period}.\nEvidence card\n{e0}\nVariance drivers:\n{dblk}\n"
                f"Supporting ledger transactions:\n{evlab}\n\n{RULES_TXT}\nQuestion: {q}\n{instr} {cite}")
        evr = _ev_rows(s, ev, idmap)
        meta.update(idmap=idmap, ev_driver=ev_driver, drivers=drivers,
                    card_vals=card_values(s, drivers, T, evr), card_f=card_fields(s, drivers, T, evr),
                    entity_names=_entity_names(drivers, P["L"], s.dims)[0],
                    entity_display=_entity_names(drivers, P["L"], s.dims)[1])
    return [{"role": "system", "content": SYS}, {"role": "user", "content": user}], meta


def _trim_to_valid(code, max_drop=8):
    """Strong-baseline harness: drop trailing lines of a truncated program until it compiles."""
    lines = code.rstrip().split("\n")
    for _ in range(max_drop + 1):
        try:
            compile("\n".join(lines), "prog", "exec")
            return "\n".join(lines)
        except SyntaxError:
            lines = lines[:-1]
            if not lines:
                break
    return code


def run_pal(code, scope, timeout=40):
    code = _trim_to_valid(code)
    with tempfile.TemporaryDirectory() as d:
        for nm, df in (("cy", scope.cy.drop(columns=["text"])), ("py", scope.py.drop(columns=["text"])), ("budget", scope.budget)):
            df.to_parquet(f"{d}/{nm}.parquet"); df.to_csv(f"{d}/{nm}.csv", index=False)
        pre = ("import pandas as pd, numpy as np\ncy=pd.read_parquet('cy.parquet');py=pd.read_parquet('py.parquet');"
               "budget=pd.read_parquet('budget.parquet')\n")
        open(f"{d}/prog.py", "w").write(pre + code)
        try:
            r = subprocess.run(["python3", "-I", "prog.py"], cwd=d, capture_output=True, text=True, timeout=timeout)
            return r.stdout.strip()[:2000], r.returncode == 0 and len(r.stdout.strip()) > 0
        except subprocess.TimeoutExpired:
            return "", False


def postprocess(method, raw, meta, P):
    s, T = P["scope"], P["T"]
    info = {}
    if method == "PAL":
        m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", raw, re.S)
        code = m.group(1) if m else raw
        out, ok = run_pal(code, s)
        info["pal_ok"] = ok
        return out, info
    if method in VERIFIED:
        txt, st = verify_repair(raw, s, T, meta["drivers"], meta["card_vals"], meta["ev_driver"], P["ids"],
                                meta["entity_names"], mode="full", entity_display=meta.get("entity_display"),
                                card_f=meta.get("card_f"))
        info.update(st)
        return txt, info
    if method == "VERA-noPointer":
        txt, st = verify_repair(raw, s, T, meta["drivers"], meta["card_vals"], meta["ev_driver"], P["ids"],
                                meta["entity_names"], mode="global")
        info.update(st)
        return txt, info
    return norm_tags(raw.strip()), info
