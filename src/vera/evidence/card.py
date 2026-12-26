"""Context builders for every method (what the LLM is allowed to see)."""
from __future__ import annotations
from ..attribution.identities import aggregate, direction_label

TYPE_LABEL = {
    "RATE": "rate variance (higher average payment per transaction)",
    "PRICE": "price variance (realised unit prices differ from plan)",
    "VOLUME": "volume variance (number/quantity of transactions differs from plan)",
    "NEW": "unbudgeted new spending/sales",
    "DUPLICATE": "possible duplicate posting (same invoice and amount posted twice)",
    "ONE_OFF": "one-off unusually large transaction",
    "MISPOST": "possible misposting (vendor normally belongs to another cost centre)",
    "UNDERSPEND": "budgeted spending that did not recur (no or fewer payments)",
    "LOST": "lost/absent customer (planned purchases did not recur)",
    "MIX": "sales-mix variance",
    "UNTYPED": "",
}


def money(x, cur):
    s = "-" if x < 0 else ""
    return f"{s}{cur}{abs(x):,.0f}"


def pct(x):
    return f"{x:.1f}%"


def totals(scope, L):
    B, A = float(L.B.sum()), float(L.A.sum())
    V = A - B
    return dict(B=B, A=A, V=V, pct=100 * V / B if B else 0.0, dir=direction_label(scope.kind, V))


def header(scope, T):
    c = scope.currency
    what = scope.subject or ("Spending" if scope.kind == "expense" else "Sales revenue")
    return (f"Scope: {scope.name}, {scope.period} ({what}).\n"
            f"Total budget {money(T['B'], c)}; total actual {money(T['A'], c)}; "
            f"variance (actual minus budget) {money(T['V'], c)} ({pct(T['pct'])} of budget).")


def qty_str(q):
    q = float(q)
    return str(int(q)) if q.is_integer() else f"{q:g}"


def txn_line(scope, row, per):
    c = scope.currency
    lab = "current period" if per == "cy" else "prior period"
    if scope.kind == "expense":
        return (f"{row.date} | {row.vendor} | account {row.account} | doc {row.doc} | invoice {row.invoice or '-'} "
                f"| {row.doctype} | {money(row.amount, c)} ({lab})")
    return (f"{row.date} | {row['product']} | customer {row.customer} | invoice {row.invoice} | "
            f"qty {qty_str(row.qty)} @ {c}{row.price:.2f} = {money(row.amount, c)} ({lab})")


def txn_block(scope, retrieved, tagged=True):
    cy = scope.cy.set_index("txn_id"); py = scope.py.set_index("txn_id")
    lines, idmap = [], {}
    for i, r in enumerate(retrieved, 1):
        tid, per = r[0], r[1]
        src = cy if per == "cy" else py
        if tid not in src.index:
            continue
        row = src.loc[tid]
        tag = f"[T{i}] " if tagged else "- "
        lines.append(tag + txn_line(scope, row, per))
        idmap[f"T{i}"] = tid
    return "\n".join(lines), idmap


def table_block(scope, L, top=10):
    c = scope.currency
    out = []
    for d in scope.dims:
        a = aggregate(L, d)
        a = a.reindex(a.V.abs().sort_values(ascending=False).index).head(top)
        out.append(f"Budget vs actual by {d} (top {top} by absolute variance):")
        for r in a.itertuples():
            out.append(f"- {getattr(r, d)}: budget {money(r.B, c)}, actual {money(r.A, c)}, variance {money(r.V, c)}")
    return "\n".join(out)


def driver_block(scope, drivers, T, typed=True, tagged=True):
    c = scope.currency
    lines = []
    for k, d in enumerate(drivers, 1):
        ent = ", ".join(f"{dim} {v}" for dim, v in d["values"].items())
        share = 100 * d["g"] / T["V"] if abs(T["V"]) > 1e-9 else 0.0
        tag = f"[E{k}] " if tagged else "- "
        what = "variance contribution"
        if typed and d.get("comp") in ("c_rate", "c_vol") and scope.kind == "revenue":
            what = "price-variance contribution" if d["comp"] == "c_rate" else "volume-variance contribution"
        elif typed and d["kind"] == "rule":
            what = "variance contribution of the flagged transactions"
        s = f"{tag}{ent}: {what} {money(d['g'], c)}"
        if typed:
            s += f" ({direction_label(scope.kind, d['g'])}; {share:.1f}% of total variance)"
            if d["kind"] == "elem":
                s += f"; budget {money(d['B'], c)}, actual {money(d['A'], c)}"
                comp = ("price" if scope.kind == "revenue" else "rate")
                s += f"; {comp} component {money(d['c_rate'], c)}, volume component {money(d['c_vol'], c)}"
            if d.get("type") and d["type"] != "UNTYPED":
                s += f"; driver type: {TYPE_LABEL[d['type']]}"
            if d.get("flags"):
                s += "; further control-test finding: " + ", ".join(
                    f"{TYPE_LABEL[r]} ({100 * sh:.0f}% of the contribution)" for r, sh in d["flags"])
        else:
            if d["kind"] == "elem":
                s += f"; budget {money(d['B'], c)}, actual {money(d['A'], c)}"
        lines.append(s)
    return "\n".join(lines)


def card_values(scope, drivers, T, ev_rows):
    """Numeric values that the verifier accepts, keyed by item id."""
    vals = {"E0": [T["B"], T["A"], T["V"], abs(T["V"]), T["pct"], abs(T["pct"])]}
    for k, d in enumerate(drivers, 1):
        share = 100 * d["g"] / T["V"] if abs(T["V"]) > 1e-9 else 0.0
        v = [d["g"], abs(d["g"]), share, abs(share)] + [100 * sh for _, sh in d.get("flags", [])]
        if d["kind"] == "elem":
            v += [d["B"], d["A"], d["c_rate"], abs(d["c_rate"]), d["c_vol"], abs(d["c_vol"])]
            if d["B"]:
                v += [100 * (d["A"] - d["B"]) / d["B"], abs(100 * (d["A"] - d["B"]) / d["B"])]
        vals[f"E{k}"] = v
    for tag, row in ev_rows.items():
        vals[tag] = [row["amount"], abs(row["amount"])] + ([row["qty"], row["price"]] if "price" in row else [])
    return vals
