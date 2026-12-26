"""VA-NSF-Variance baseline: the Verifier-Actor Neuro-Symbolic Framework of Qin et al. (2026),
transferred from transaction execution to variance explanation.

Actor: the LLM emits a typed claim AST under grammar-constrained decoding (JSON schema ->
GBNF): entity, field, value, unit, direction, type and evidence ids (ids restricted to the
card).  Verifier: schema checks plus an answer-set program (clingo) with integrity constraints
for invalid_citation, unsupported_value, wrong_field, wrong_entity, wrong_direction and
unsupported_type.  Repair: the structured violation report is returned to the actor for at most
J rounds.  Claims still in violation are withheld; if none remains the system abstains.
Verified claims are rendered by fixed templates.
"""
from __future__ import annotations
import json
import time
import numpy as np
import clingo
from ..evidence.card import money, TYPE_LABEL
from ..attribution.identities import direction_label

FIELDS = ["budget", "actual", "variance", "pct_budget", "share", "rate", "volume", "amount"]
TYPES = ["none", "rate", "price", "volume", "new", "duplicate", "one_off", "mispost", "underspend", "lost"]
PCT = {"pct_budget", "share"}

ASP = r"""
compat(F,F) :- field(F).
compat(actual,amount). compat(amount,actual). compat(amount,variance). compat(variance,amount).
valid_cite(C) :- cites(C,I), item(I).
violation(C,invalid_citation) :- cites(C,I), not item(I).
violation(C,no_citation) :- claim(C), not valid_cite(C).
supported(C) :- cites(C,I), item(I), cfield(C,F), compat(F,F2), fv(I,F2,W), cval(C,V), ctol(C,T), V-W <= T, W-V <= T.
anyfield(C) :- cites(C,I), item(I), fv(I,F2,W), cval(C,V), ctol(C,T), V-W <= T, W-V <= T.
violation(C,wrong_field) :- claim(C), anyfield(C), not supported(C).
violation(C,unsupported_value) :- claim(C), not anyfield(C).
entity_ok(C) :- cites(C,I), item(I), ent(I,E), cent(C,E).
violation(C,wrong_entity) :- claim(C), valid_cite(C), not entity_ok(C).
violation(C,wrong_direction) :- cent(C,E), cdir(C,D), D != none, truedir(E,D2), D != D2.
hastype(E) :- truetype(E,_).
type_ok(C) :- cent(C,E), ctype(C,Ty), truetype(E,Ty).
violation(C,unsupported_type) :- cent(C,E), ctype(C,Ty), Ty != none, hastype(E), not type_ok(C).
#show violation/2.
"""


def schema(entities, tags, max_claims=4):
    return {"type": "object", "properties": {"claims": {"type": "array", "minItems": 1, "maxItems": max_claims, "items": {
        "type": "object", "properties": {
            "entity": {"type": "string", "enum": entities},
            "field": {"type": "string", "enum": FIELDS},
            "value": {"type": "number"},
            "unit": {"type": "string", "enum": ["currency", "percent"]},
            "direction": {"type": "string", "enum": ["unfavorable", "favorable", "none"]},
            "type": {"type": "string", "enum": TYPES},
            "evidence": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string", "enum": tags}}},
        "required": ["entity", "field", "value", "unit", "direction", "type", "evidence"]}}},
        "required": ["claims"]}


class Card:
    """Symbolic view of the evidence card shared with VERA."""

    def __init__(self, P, drivers, card_f, ev_driver, entity_display):
        s, T = P["scope"], P["T"]
        self.scope, self.T, self.drivers = s, T, drivers
        self.card_f, self.ev_driver = card_f, ev_driver
        self.ent_name = {0: "TOTAL"}
        for k in range(1, len(drivers) + 1):
            nm = entity_display.get(k) or " / ".join(map(str, drivers[k - 1]["values"].values()))
            while nm in self.ent_name.values():
                nm += " "
            self.ent_name[k] = nm
        self.name2k = {v: k for k, v in self.ent_name.items()}
        self.item_ent = {"E0": 0}
        for k in range(1, len(drivers) + 1):
            self.item_ent[f"E{k}"] = k
        for t, e in ev_driver.items():
            self.item_ent[t] = int(e[1:])
        self.dir = {0: direction_label(s.kind, T["V"])}
        self.typ = {0: "none"}
        for k, d in enumerate(drivers, 1):
            self.dir[k] = direction_label(s.kind, d["g"])
            self.typ[k] = (d.get("type") or "UNTYPED").lower().replace("untyped", "none")
        self.tags = list(card_f.keys())

    def facts(self):
        out = [f"field({f})." for f in FIELDS]
        for it, fd in self.card_f.items():
            iid = it.lower()
            out.append(f"item({iid}).")
            if it in self.item_ent:
                out.append(f"ent({iid},ent{self.item_ent[it]}).")
            for f, vs in fd.items():
                for v in vs:
                    if np.isfinite(v):
                        w = int(round(abs(v) * (10 if f in PCT else 1)))
                        out.append(f"fv({iid},{f},{w}).")
        for k in self.ent_name:
            d = self.dir[k].replace("on budget", "none")
            out.append(f"truedir(ent{k},{d}).")
            if k > 0:                       # driver types (incl. further control findings); the total has none
                out.append(f"truetype(ent{k},{self.typ[k]}).")
                for r, _ in self.drivers[k - 1].get("flags", []):
                    out.append(f"truetype(ent{k},{r.lower()}).")
        return out

    def claim_facts(self, claims):
        out = []
        for i, c in enumerate(claims):
            f = c["field"]
            v = abs(float(c["value"]))
            pct = f in PCT
            dec = len(repr(float(c["value"])).split(".")[1].rstrip("0")) if "." in repr(float(c["value"])) else 0
            unit = 10 ** -dec
            tol = max(0.5 * unit, 0.06 if pct else 0.005 * v)
            scale = 10 if pct else 1
            out.append(f"claim({i}). cfield({i},{f}). cval({i},{int(round(v * scale))}). "
                       f"ctol({i},{max(1, int(round(tol * scale)))}).")
            k = self.name2k.get(c["entity"])
            if k is not None:
                out.append(f"cent({i},ent{k}).")
            out.append(f"cdir({i},{c['direction']}). ctype({i},{c['type']}).")
            for e in c["evidence"]:
                out.append(f"cites({i},{str(e).lower()}).")
        return out

    def verify(self, claims):
        ctl = clingo.Control(["--warn=none"])
        ctl.add("base", [], ASP + "\n".join(self.facts() + self.claim_facts(claims)))
        ctl.ground([("base", [])])
        viol = []
        with ctl.solve(yield_=True) as h:
            for m in h:
                for sym in m.symbols(shown=True):
                    viol.append((sym.arguments[0].number, str(sym.arguments[1])))
                break
        return sorted(set(viol))


def report(claims, viol, card):
    """Structured violation report: violated constraint, offending AST field and the card-side bound."""
    lines = []
    for i, v in viol:
        c = claims[i]
        k = card.name2k.get(c["entity"])
        hint = ""
        if v == "unsupported_type" and k is not None:
            hint = f"; the card types {c['entity']} as '{card.typ[k]}'"
        elif v == "wrong_direction" and k is not None:
            hint = f"; the card labels {c['entity']} as '{card.dir[k]}'"
        elif v == "wrong_entity":
            ents = {card.ent_name.get(card.item_ent.get(e), "?") for e in c["evidence"]}
            hint = f"; the cited items belong to {sorted(ents)}"
        elif v in ("wrong_field", "unsupported_value"):
            fv = {e: card.card_f.get(e, {}).get(c["field"]) for e in c["evidence"]}
            fv = {e: [round(x, 1) for x in vals] for e, vals in fv.items() if vals}
            hint = f"; field '{c['field']}' of the cited items is {fv}" if fv else \
                   f"; the cited items have no field '{c['field']}'"
        lines.append(f"- claim {i + 1} (entity={c['entity']}, field={c['field']}, value={c['value']}, "
                     f"evidence={c['evidence']}): {v}{hint}")
    return "\n".join(lines)


def render(card, claims):
    s, cur = card.scope, card.scope.currency
    what = "spending" if s.kind == "expense" else "revenue"
    out = []
    for c in claims:
        ent = c["entity"].strip()
        v = abs(float(c["value"]))
        tags = "".join(f"[{e}]" for e in dict.fromkeys(c["evidence"]))
        d = "" if c["direction"] == "none" else f" ({c['direction']})"
        lab = TYPE_LABEL.get(c["type"].upper(), "") if c["type"] != "none" and c["entity"].strip() != "TOTAL" else ""
        subj = f"Total {what}" if ent == "TOTAL" else ent
        f = c["field"]
        if f == "variance":
            sent = (f"The total variance is {money(v, cur)}{d}" if ent == "TOTAL" else
                    f"{subj} contributed a variance of {money(v, cur)}{d}")
        elif f == "budget":
            sent = f"{subj} had a budget of {money(v, cur)}"
        elif f == "actual":
            sent = f"{subj} came to an actual {what} of {money(v, cur)}"
        elif f == "pct_budget":
            sent = f"{subj} deviated from budget by {v:.1f}%{d}"
        elif f == "share":
            sent = f"{subj} accounts for {v:.1f}% of the total variance"
        elif f == "rate":
            sent = f"{subj} shows a {'price' if s.kind == 'revenue' else 'rate'} component of {money(v, cur)}"
        elif f == "volume":
            sent = f"{subj} shows a volume component of {money(v, cur)}"
        else:
            sent = f"{subj} includes a posting of {money(v, cur)}"
        if lab:
            sent += f", attributed to {lab}"
        out.append(sent + f" {tags}.")
    return " ".join(out)


def run_vansf(llm, msgs_card, card, J=3, max_tokens=512):
    """Actor-verifier-repair loop.  Returns (text, info)."""
    entities = list(card.ent_name.values())
    sch = schema(entities, card.tags)
    instr = ("Return a JSON object {\"claims\": [...]} with at most 4 claims that explain the variance. Each claim "
             "states one number copied from the evidence card: entity (TOTAL or a driver entity exactly as listed), "
             "field (budget, actual, variance, pct_budget, share, rate, volume or amount), value, unit, direction, "
             "driver type, and the evidence tags of the items that contain the number. The first claim must be the "
             "total variance.")
    msgs = [msgs_card[0], {"role": "user", "content": msgs_card[1]["content"] + "\n" + instr}]
    info = dict(rounds=0, gen_sec=0.0, prompt_tokens=0, completion_tokens=0, parse_fail=0, n_claims=0,
                n_kept=0, abstain=0, viol_first=0, viol_last=0, fixed_point=0, raw="")
    claims, viol = [], []
    best, prev = None, None
    for r in range(J + 1):
        t0 = time.time()
        out = llm.create_chat_completion(messages=msgs, max_tokens=max_tokens, temperature=0.0, seed=0,
                                         response_format={"type": "json_object", "schema": sch})
        info["gen_sec"] += time.time() - t0
        info["prompt_tokens"] += out["usage"]["prompt_tokens"]
        info["completion_tokens"] += out["usage"]["completion_tokens"]
        info["rounds"] = r + 1
        raw = out["choices"][0]["message"]["content"]
        info["raw"] += ("\n---\n" if r else "") + raw
        try:
            claims = [c for c in json.loads(raw)["claims"] if all(k in c for k in ("entity", "field", "value", "evidence"))]
        except Exception:
            info["parse_fail"] += 1
            claims = []
        if not claims:
            viol = [(-1, "schema")]
        else:
            viol = card.verify(claims)
        if r == 0:
            info["viol_first"] = len(viol)
        nkeep = len([c for i, c in enumerate(claims) if i not in {j for j, _ in viol}])
        if best is None or nkeep > best[0] or (nkeep == best[0] and len(viol) < len(best[2])):
            best = (nkeep, claims, viol)
        if not viol:
            break
        sig = json.dumps(claims, sort_keys=True)
        if sig == prev:                   # fixed point: the actor reproduced the rejected AST
            info["fixed_point"] = 1
            break
        prev = sig
        msgs = msgs[:2] + [{"role": "assistant", "content": raw},
                           {"role": "user", "content": "The symbolic verifier rejected these claims:\n"
                            + (report(claims, [v for v in viol if v[0] >= 0], card) or "- output does not follow the schema")
                            + "\nReturn the corrected JSON object with all claims, fixing each violation."}]
    _, claims, viol = best
    info["viol_last"] = len(viol)
    bad = {i for i, _ in viol}
    kept = [c for i, c in enumerate(claims) if i not in bad]
    info["n_claims"], info["n_kept"] = len(claims), len(kept)
    if not kept:
        info["abstain"] = 1
        return "", info
    return render(card, kept), info
