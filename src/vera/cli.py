"""Command-line interface: ``vera demo | schema | scopes | analyze | explain | ask``.

Ledgers are read from CSV or parquet files with a JSON schema file::

    {
      "ledger": {"kind": "expense", "date": "posting_date", "amount": "amount", "budget_line": "gl_account",
                 "counterparty": "supplier", "unit": "department", "freq": "Y"},
      "budget": {"budget_line": "gl_account", "amount": "budget", "unit": "department", "period": "fiscal_year"},
      "prior": "previous",
      "growth": 0.05
    }

``vera schema --kind expense`` prints a template.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .api import VERA
from .ledger.schema import BudgetSchema, Ledger, LedgerSchema

TEMPLATES = {
    "expense": {"ledger": {"kind": "expense", "date": "posting_date", "amount": "amount", "budget_line": "gl_account",
                           "counterparty": "supplier", "unit": "department", "freq": "Y", "txn_id": "posting_id",
                           "doc": "document_no", "invoice": "invoice_no", "invoice_date": "invoice_date",
                           "description": "description", "currency": "$", "dataset": "CITY"},
                "budget": {"budget_line": "gl_account", "amount": "budget", "unit": "department",
                           "period": "fiscal_year"},
                "prior": "previous"},
    "revenue": {"ledger": {"kind": "revenue", "date": "invoice_date", "quantity": "quantity", "price": "unit_price",
                           "budget_line": "sku", "counterparty": "customer", "unit": "region", "freq": "M",
                           "txn_id": "line_id", "invoice": "invoice_no", "currency": "EUR ", "dataset": "WHOLESALE"},
                "prior": "last_year", "growth": 0.05},
}


def load_ledger(postings: str, schema_path: str, budget: str = None) -> Ledger:
    cfg = json.load(open(schema_path))
    ls = LedgerSchema.from_dict(cfg["ledger"])
    bs = BudgetSchema.from_dict(cfg["budget"]) if budget and cfg.get("budget") else None
    if budget and bs is None:
        raise SystemExit("the schema file needs a 'budget' section when --budget is given")
    return Ledger.read_csv(postings, ls, budget=budget, budget_schema=bs, prior=cfg.get("prior", "previous"),
                           growth=cfg.get("growth", 0.05))


def _ledger_args(p):
    p.add_argument("postings", help="posting table (CSV or parquet)")
    p.add_argument("--schema", required=True, help="JSON schema file (see `vera schema`)")
    p.add_argument("--budget", help="budget table (CSV or parquet); omit to plan from the prior period")


def _scope_args(p):
    p.add_argument("--unit", help="organisational unit (default: the only unit)")
    p.add_argument("--period", help="period label (default: the latest period with a prior period)")


def _engine_args(p, llm=True):
    if llm:
        p.add_argument("--llm", default=None,
                       help="none (default) | llama-cpp:PATH.gguf | openai:MODEL | openai:MODEL@http://HOST:PORT/v1")
        p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("-k", type=int, default=10, help="evidence budget (default 10)")
    p.add_argument("--drivers", type=int, default=5, help="number of drivers (default 5)")


def _out(text: str, path: str = None):
    if path:
        open(path, "w", encoding="utf-8").write(text)
        print(f"written {path}", file=sys.stderr)
    else:
        print(text)


def _engine(a) -> VERA:
    return VERA(llm=getattr(a, "llm", None), k=a.k, max_drivers=a.drivers,
                max_tokens=getattr(a, "max_tokens", 200))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vera", description="Verifiable, evidence-grounded financial variance analysis.")
    ap.add_argument("--version", action="version", version=f"vera {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="explain a variance in the bundled synthetic ledgers")
    p.add_argument("--ledger", choices=["expense", "revenue"], default="expense")
    _scope_args(p); _engine_args(p)
    p.add_argument("--format", choices=["markdown", "json", "text"], default="markdown")

    p = sub.add_parser("schema", help="print a schema template")
    p.add_argument("--kind", choices=["expense", "revenue"], default="expense")

    p = sub.add_parser("scopes", help="list scopes with totals and the main driver")
    _ledger_args(p); _engine_args(p, llm=False)
    p.add_argument("--format", choices=["table", "csv", "json"], default="table")
    p.add_argument("--out")

    p = sub.add_parser("analyze", help="drivers and evidence of one scope (no LLM)")
    _ledger_args(p); _scope_args(p); _engine_args(p, llm=False)
    p.add_argument("--format", choices=["markdown", "json", "card"], default="markdown")
    p.add_argument("--out")

    p = sub.add_parser("explain", help="verified explanation of one scope")
    _ledger_args(p); _scope_args(p); _engine_args(p)
    p.add_argument("--question")
    p.add_argument("--format", choices=["markdown", "json", "text"], default="markdown")
    p.add_argument("--out")

    p = sub.add_parser("ask", help="answer an analyst's question about one scope")
    _ledger_args(p); _scope_args(p); _engine_args(p)
    p.add_argument("question")
    p.add_argument("--mode", choices=["intent", "free"], default="intent")
    p.add_argument("--format", choices=["text", "json"], default="text")

    a = ap.parse_args(argv)
    if a.cmd == "schema":
        print(json.dumps(TEMPLATES[a.kind], indent=2))
        return 0
    if a.cmd == "demo":
        from .demo import demo_expense, demo_revenue
        led = demo_expense() if a.ledger == "expense" else demo_revenue()
        unit = a.unit or ("Public Works" if a.ledger == "expense" else "North")
        period = a.period or ("2024" if a.ledger == "expense" else "2024-06")
        ex = _engine(a).explain(led.scope(unit=unit, period=period))
        print(ex.to_markdown() if a.format == "markdown" else ex.to_json(indent=2) if a.format == "json" else ex.text)
        return 0

    led = load_ledger(a.postings, a.schema, a.budget)
    eng = _engine(a)
    if a.cmd == "scopes":
        import pandas as pd
        rows = []
        for s in led.scopes():
            r = eng.analyze(s)
            top = r.drivers[0] if r.drivers else None
            rows.append(dict(unit=s.unit, period=s.period, budget=round(r.budget, 2), actual=round(r.actual, 2),
                             variance=round(r.variance, 2), variance_pct=round(r.variance_pct, 1), direction=r.direction,
                             top_driver=top.label if top else "", top_type=top.type if top else "",
                             top_contribution=round(top.variance, 2) if top else None,
                             control_findings=len(r.flags)))
        df = pd.DataFrame(rows)
        _out(df.to_string(index=False) if a.format == "table" else df.to_csv(index=False) if a.format == "csv"
             else df.to_json(orient="records", indent=2), a.out)
        return 0
    scope = led.scope(unit=a.unit, period=a.period)
    if a.cmd == "analyze":
        r = eng.analyze(scope)
        _out(r.to_markdown() if a.format == "markdown" else r.card if a.format == "card"
             else json.dumps(r.to_dict(), indent=2, default=str), a.out)
        return 0
    if a.cmd == "explain":
        ex = eng.explain(scope, question=a.question)
        _out(ex.to_markdown() if a.format == "markdown" else ex.to_json(indent=2) if a.format == "json" else ex.text,
             a.out)
        return 0
    if a.cmd == "ask":
        ans = eng.ask(scope, a.question, mode=a.mode)
        print(ans.text if a.format == "text" else json.dumps(ans.to_dict(), indent=2))
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
