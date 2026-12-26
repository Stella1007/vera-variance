"""VERA-Template: deterministic, LLM-free rendering of the same evidence card."""
from __future__ import annotations
from ..evidence.card import money, pct, TYPE_LABEL
from ..attribution.identities import direction_label

CAUTIOUS = {"DUPLICATE": "a possible duplicate posting (same invoice and amount posted twice)",
            "MISPOST": "a possible misposting (the vendor normally belongs to another cost centre)",
            "ONE_OFF": "a one-off unusually large transaction"}


def render_template(P, drivers, ev_driver, entity_display, max_sent=4, share_min=0.15):
    s, T = P["scope"], P["T"]
    cur = s.currency
    what = "spending" if s.kind == "expense" else "revenue"
    out = [f"Actual {what} of {money(T['A'], cur)} against a budget of {money(T['B'], cur)} gives a variance of "
           f"{money(T['V'], cur)} ({pct(abs(T['pct']))} of budget, {direction_label(s.kind, T['V'])}) [E0]."]
    tot = sum(abs(d["g"]) for d in drivers) or 1.0
    for k, d in enumerate(drivers[:3], 1):
        if len(out) >= max_sent:
            break
        if k > 1 and abs(d["g"]) < share_min * tot:
            continue
        ent = entity_display.get(k) or " / ".join(str(v) for v in d["values"].values())
        share = 100 * d["g"] / T["V"] if abs(T["V"]) > 1e-9 else 0.0
        lab = CAUTIOUS.get(d.get("type"), TYPE_LABEL.get(d.get("type", "UNTYPED"), ""))
        ev = "".join(f"[{t}]" for t in [t for t, e in ev_driver.items() if e == f"E{k}"][:2])
        sent = (f"{ent} contributed {money(d['g'], cur)} ({direction_label(s.kind, d['g'])}; "
                f"{abs(share):.1f}% of the total variance)")
        if lab:
            sent += f", attributed to {lab}"
        for r, sh in d.get("flags", []):
            sent += f"; {CAUTIOUS.get(r, TYPE_LABEL.get(r, ''))} accounts for {100 * sh:.0f}% of it"
        if d["kind"] == "elem" and d.get("type") in ("RATE", "PRICE", "VOLUME"):
            comp = "price" if s.kind == "revenue" else "rate"
            sent += (f"; its {comp} component is {money(d['c_rate'], cur)} and its volume component "
                     f"{money(d['c_vol'], cur)}")
        out.append(sent + f" [E{k}]{ev}.")
    return " ".join(out)
