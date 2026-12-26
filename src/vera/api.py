"""High-level interface: ``VERA().analyze(scope)``, ``.explain(scope)`` and ``.ask(scope, question)``.

The engine runs the paper's pipeline:

1. accounting-rule layer: exact variance identities and control tests,
2. TAVS: typed driver localisation,
3. ESR: evidence-sufficient retrieval of supporting postings,
4. evidence card -> LLM (or the LLM-free template) -> accounting-semantic verification and repair -> final
   re-verification.

Everything except the LLM call is deterministic, and every number in a returned explanation is checked against
the evidence card.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .attribution.controls import rule_flags
from .attribution.identities import build_leaves, direction_label
from .attribution.tavs import tavs
from .evidence.card import TYPE_LABEL, money, pct, totals
from .evidence.retrieval import esr
from .explain.methods import RULES_TXT, build, identifier_strings, postprocess
from .explain.qa import INTENTS, facet_prompt, intent_messages, parse_intent, route, template_answer
from .explain.template import render_template
from .explain.verify import norm_tags, verify_repair
from .ledger.scope import Scope
from .llm.base import LLM, Completion, get_llm


# ---------------------------------------------------------------------------------------------- results
@dataclasses.dataclass
class Driver:
    """One localised variance driver (an evidence-card item ``E1``, ``E2``, ...)."""
    tag: str
    label: str
    values: Dict[str, str]
    source: str                 # "element" (a dimension value or cell) or "control" (postings flagged by a test)
    type: str                   # RATE, PRICE, VOLUME, NEW, UNDERSPEND, LOST, DUPLICATE, ONE_OFF, MISPOST, ...
    type_label: str
    variance: float             # contribution to the total variance (actual minus budget)
    share: float                # contribution as a share of the total variance
    direction: str              # favorable / unfavorable
    budget: Optional[float] = None
    actual: Optional[float] = None
    rate_component: Optional[float] = None    # rate (expense) or price (revenue) component
    volume_component: Optional[float] = None
    control_findings: List[Dict[str, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class EvidenceItem:
    """One supporting posting (an evidence-card item ``T1``, ``T2``, ...)."""
    tag: str
    txn_id: str
    supports: str               # driver tag, e.g. "E1"
    period: str                 # "current" or "prior" (prior-period postings evidence a decrease)
    date: str
    budget_line: str
    counterparty: str
    amount: float
    responsibility: float       # variance the posting is responsible for (ESR ranking score)
    quantity: Optional[float] = None
    price: Optional[float] = None


@dataclasses.dataclass
class VarianceAnalysis:
    """Deterministic result of :meth:`VERA.analyze` (no LLM involved)."""
    scope: Scope
    budget: float
    actual: float
    variance: float
    variance_pct: float
    direction: str
    drivers: List[Driver]
    evidence: List[EvidenceItem]
    card: str                   # the evidence card exactly as the LLM sees it
    flags: pd.DataFrame = dataclasses.field(repr=False)   # control-test findings on current-period postings
    leaves: pd.DataFrame = dataclasses.field(repr=False)  # budget-line x counterparty decomposition
    _state: dict = dataclasses.field(default=None, repr=False)

    def to_dict(self) -> dict:
        s = self.scope
        return {"scope": {"id": s.sid, "name": s.name, "period": s.period, "kind": s.kind, "currency": s.currency},
                "totals": {"budget": self.budget, "actual": self.actual, "variance": self.variance,
                           "variance_pct": self.variance_pct, "direction": self.direction},
                "drivers": [dataclasses.asdict(d) for d in self.drivers],
                "evidence": [dataclasses.asdict(e) for e in self.evidence],
                "control_findings": self.flags.to_dict(orient="records")}

    def drivers_frame(self) -> pd.DataFrame:
        return pd.DataFrame([dataclasses.asdict(d) for d in self.drivers])

    def evidence_frame(self) -> pd.DataFrame:
        return pd.DataFrame([dataclasses.asdict(e) for e in self.evidence])

    def to_markdown(self) -> str:
        s, c = self.scope, self.scope.currency
        out = [f"## {s.name}, {s.period}", "",
               f"Budget {money(self.budget, c)} · actual {money(self.actual, c)} · variance {money(self.variance, c)} "
               f"({pct(self.variance_pct)} of budget, {self.direction})", "",
               "| | Driver | Type | Contribution | Share | Direction |", "|---|---|---|---:|---:|---|"]
        for d in self.drivers:
            out.append(f"| {d.tag} | {d.label} | {d.type_label or d.type} | {money(d.variance, c)} | "
                       f"{100 * d.share:.1f}% | {d.direction} |")
        if self.evidence:
            out += ["", "| | Posting | Date | Counterparty | Budget line | Amount | Supports |",
                    "|---|---|---|---|---|---:|---|"]
            for e in self.evidence:
                out.append(f"| {e.tag} | {e.txn_id} ({e.period}) | {e.date} | {e.counterparty} | {e.budget_line} | "
                           f"{money(e.amount, c)} | {e.supports} |")
        return "\n".join(out)

    def __str__(self) -> str:
        return self.to_markdown()


@dataclasses.dataclass
class Explanation:
    """A verified explanation (result of :meth:`VERA.explain`)."""
    text: str                   # verified explanation, with evidence tags such as [E1][T3]
    raw: str                    # LLM output before verification (equal to text for the template)
    analysis: VarianceAnalysis
    question: str
    backend: str
    verification: Dict[str, Any]
    usage: Dict[str, Any]

    @property
    def plain_text(self) -> str:
        """The explanation without evidence tags."""
        import re
        return re.sub(r"\s*\[[ET]\d+\]", "", self.text).strip()

    def to_dict(self) -> dict:
        return {"question": self.question, "text": self.text, "raw": self.raw, "backend": self.backend,
                "verification": self.verification, "usage": self.usage, "analysis": self.analysis.to_dict()}

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), default=_jsonable, **kw)

    def to_markdown(self) -> str:
        v = self.verification
        if self.backend == "template":
            how = "rendered from the evidence card without an LLM"
        elif v:
            how = (f"{self.backend}; verified: {v.get('claims_supported', 0)} claims supported as written, "
                   f"{v.get('repairs', 0)} repaired, {v.get('removed', 0)} sentences removed")
        else:
            how = f"{self.backend}; not verified"
        return (f"{self.analysis.to_markdown()}\n\n**Question.** {self.question}\n\n**Explanation** ({how}).\n\n"
                f"{self.text}\n")

    def __str__(self) -> str:
        return self.text


@dataclasses.dataclass
class Answer:
    """Answer to an analyst's question (result of :meth:`VERA.ask`)."""
    question: str
    intent: str
    text: str
    raw: str
    mode: str                   # "intent" (intent-guided rendering) or "free" (verified free-form generation)
    backend: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def __str__(self) -> str:
        return self.text


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ---------------------------------------------------------------------------------------------- engine
class VERA:
    """Verifiable, evidence-grounded variance analysis.

    Parameters
    ----------
    llm : backend, spec string or None
        ``None`` renders explanations from the evidence card without an LLM. A spec string such as
        ``"llama-cpp:models/qwen1.5b.gguf"`` or ``"openai:gpt-4o-mini"`` is passed to :func:`vera.llm.get_llm`;
        any :class:`vera.llm.LLM` instance also works.
    k : evidence budget (number of supporting postings on the card)
    max_drivers : number of drivers TAVS selects (K)
    theta : TAVS specificity-refinement threshold
    rho : ESR sufficiency target (share of each driver's contribution the evidence must cover)
    verify : verify and repair LLM output (disable only for ablations)
    max_tokens : generation budget of an explanation
    """

    def __init__(self, llm: Union[None, str, LLM] = None, k: int = 10, max_drivers: int = 5, theta: float = 0.5,
                 rho: float = 0.8, verify: bool = True, max_tokens: int = 200):
        self.llm = get_llm(llm) if isinstance(llm, str) or llm is None else llm
        self.k, self.max_drivers, self.theta, self.rho = k, max_drivers, theta, rho
        self.verify, self.max_tokens = verify, max_tokens

    @property
    def backend(self) -> str:
        return self.llm.name if self.llm is not None else "template"

    # ------------------------------------------------------------------ deterministic stages
    def analyze(self, scope: Scope, affinity=None) -> VarianceAnalysis:
        """Decompose, localise and type drivers, and retrieve sufficient evidence (no LLM)."""
        s = scope
        L = build_leaves(s)
        flags = rule_flags(s, affinity)
        T = totals(s, L)
        drv = tavs(s, L, flags, K=self.max_drivers, theta=self.theta)
        ev = esr(s, L, drv, k=self.k, rho=self.rho)
        P = dict(scope=s, L=L, flags=flags, T=T, k=self.k, drv=drv, esr=ev, ids=identifier_strings(s))
        msgs, meta = build("VERA", P)
        card = msgs[1]["content"].split(f"\n\n{RULES_TXT}")[0]
        drivers = [self._driver(s, T, j, d, meta["entity_display"][j]) for j, d in enumerate(drv, 1)]
        evidence = self._evidence(s, ev, meta["idmap"])
        return VarianceAnalysis(scope=s, budget=T["B"], actual=T["A"], variance=T["V"], variance_pct=T["pct"],
                                direction=T["dir"], drivers=drivers, evidence=evidence, card=card, flags=flags,
                                leaves=L, _state=dict(P=P, messages=msgs, meta=meta))

    @staticmethod
    def _driver(s, T, j, d, label) -> Driver:
        elem = d["kind"] == "elem"
        return Driver(tag=f"E{j}", label=label, values={k: str(v) for k, v in d["values"].items()},
                      source="element" if elem else "control", type=d.get("type", "UNTYPED"),
                      type_label=TYPE_LABEL.get(d.get("type", "UNTYPED"), ""), variance=float(d["g"]),
                      share=float(d["g"] / T["V"]) if abs(T["V"]) > 1e-9 else 0.0,
                      direction=direction_label(s.kind, d["g"]),
                      budget=float(d["B"]) if elem else None, actual=float(d["A"]) if elem else None,
                      rate_component=float(d["c_rate"]) if elem else None,
                      volume_component=float(d["c_vol"]) if elem else None,
                      control_findings=[{"test": r, "share": float(sh)} for r, sh in d.get("flags", [])])

    @staticmethod
    def _evidence(s, ev, idmap) -> List[EvidenceItem]:
        cy, py = s.cy.set_index("txn_id"), s.py.set_index("txn_id")
        tags = {tid: tag for tag, tid in idmap.items()}
        out = []
        for tid, per, x, j in ev:
            if tid not in tags:
                continue
            r = (cy if per == "cy" else py).loc[tid]
            out.append(EvidenceItem(tag=tags[tid], txn_id=str(tid), supports=f"E{j + 1}",
                                    period="current" if per == "cy" else "prior", date=str(r.date),
                                    budget_line=str(r[s.dims[0]]), counterparty=str(r[s.dims[1]]),
                                    amount=float(r.amount), responsibility=float(x),
                                    quantity=float(r.qty) if s.kind == "revenue" else None,
                                    price=float(r.price) if s.kind == "revenue" else None))
        return out

    def _resolve(self, target, affinity=None) -> VarianceAnalysis:
        return target if isinstance(target, VarianceAnalysis) else self.analyze(target, affinity)

    # ------------------------------------------------------------------ explanation
    def explain(self, target: Union[Scope, VarianceAnalysis], question: Optional[str] = None,
                affinity=None) -> Explanation:
        """Explain the variance of a scope (or of an existing analysis), optionally for a custom question."""
        a = self._resolve(target, affinity)
        P, msgs, meta = a._state["P"], a._state["messages"], a._state["meta"]
        q = question or a.scope.question
        if question:
            P = dict(P, scope=dataclasses.replace(a.scope, question=question))
            msgs, meta = build("VERA", P)
        if self.llm is None:
            text = render_template(P, meta["drivers"], meta["ev_driver"], meta["entity_display"])
            return Explanation(text=text, raw=text, analysis=a, question=q, backend="template", verification={},
                               usage={})
        c: Completion = self.llm.chat(msgs, self.max_tokens)
        if self.verify:
            text, st = postprocess("VERA", c.text, meta, P)
        else:
            text, st = norm_tags(c.text.strip()), {}
        return Explanation(text=text, raw=c.text, analysis=a, question=q, backend=c.model or self.backend,
                           verification=_summarise(st), usage={"prompt_tokens": c.prompt_tokens,
                                                               "completion_tokens": c.completion_tokens,
                                                               "seconds": round(c.seconds, 3)})

    # ------------------------------------------------------------------ questions
    def ask(self, target: Union[Scope, VarianceAnalysis], question: str, mode: str = "intent",
            affinity=None) -> Answer:
        """Answer an analyst's question from the evidence card.

        ``mode="intent"`` (default): the LLM maps the question to one of five intents (overall, contributors,
        duplicates, offsets, priority) and the matching analysis facet is rendered deterministically; without an
        LLM a keyword router picks the intent. ``mode="free"``: the LLM answers freely from the facet-annotated
        card and the answer is verified and repaired.
        """
        a = self._resolve(target, affinity)
        P, msgs, meta = a._state["P"], a._state["messages"], a._state["meta"]
        if mode == "intent":
            if self.llm is None:
                intent, raw = route(question), ""
            else:
                raw = self.llm.chat(intent_messages(question), 8).text
                intent = parse_intent(raw)
            text = template_answer(intent, P, meta["drivers"], meta["ev_driver"], meta["entity_display"])
            return Answer(question, intent, text, raw, "intent", self.backend)
        if mode == "free":
            if self.llm is None:
                raise ValueError("mode='free' needs an LLM backend")
            raw = self.llm.chat(facet_prompt(msgs, meta, question, a.scope.kind), self.max_tokens).text
            s = a.scope
            text, _ = verify_repair(raw, s, P["T"], meta["drivers"], meta["card_vals"], meta["ev_driver"], P["ids"],
                                    meta["entity_names"], mode="full", entity_display=meta["entity_display"],
                                    card_f=meta["card_f"], complete=False)
            return Answer(question, route(question), text, raw, "free", self.backend)
        raise ValueError("mode must be 'intent' or 'free'")


def _summarise(st: dict) -> dict:
    """Readable summary of the verifier's record (the full record is kept under 'detail')."""
    if not st:
        return {}
    num = {k: v for k, v in st.items() if k != "log"}
    g = lambda k: int(num.get(k, 0) or 0)
    return {"claims_supported": g("num_ok"),
            "repairs": g("num_cite_fix") + g("field_fix") + g("entity_fix") + g("num_snap") + g("dir_fix"),
            "completions": g("tag_add") + g("ent_add") + g("total_add") + g("cov_add"),
            "removed": g("sent_drop") + g("final_drop"),
            "detail": num, "log": [list(x) for x in st.get("log", [])]}


INTENT_NAMES = INTENTS
