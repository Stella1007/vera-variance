"""Controlled driver injection into real ledgers (ground truth for localisation, typing and evidence).

Each injector modifies the current-period ledger of a real scope and returns a gold record:
  type, entities (acceptable surface names), gold evidence txn ids with their variance deltas,
  and the period in which the gold evidence lives ('cy' or 'py' for counterfactual evidence).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PGH_TYPES = ["RATE", "VOLUME", "DUPLICATE", "ONE_OFF", "MISPOST", "UNDERSPEND"]
RETAIL_TYPES = ["PRICE", "VOLUME", "DUPLICATE", "ONE_OFF", "LOST"]


def _new_rows(src, n0, prefix, rng, **over):
    rows = src.copy()
    rows["txn_id"] = [f"{prefix}{n0 + i}" for i in range(len(rows))]
    for k, v in over.items():
        rows[k] = v
    return rows


def _retext(df, kind):
    if kind == "expense":
        df["text"] = (df.vendor + " | " + df.account + " | " + df.doctype + " | invoice " + df.invoice
                      + " | " + df.date + " | amount " + df.amount.round(2).astype(str))
    else:
        df["text"] = (df["product"] + " | customer " + df.customer + " | invoice " + df.invoice + " | " + df.date
                      + " | qty " + df.qty.astype(int).astype(str) + " @ " + df.price.round(2).astype(str))
    return df


def _jitter_dates(dates, rng, lo, hi, period_start, period_end):
    d = pd.Series(pd.to_datetime(dates)) + pd.to_timedelta(rng.integers(lo, hi + 1, len(dates)), unit="D")
    d = d.clip(pd.Timestamp(period_start), pd.Timestamp(period_end))
    return d.dt.strftime("%Y-%m-%d").values


def materiality_base(scope):
    """Injected magnitudes are expressed relative to the largest natural driver of the scope
    (largest |variance| of any single dimension value), floored at 5% of the scope budget."""
    from ..attribution.identities import build_leaves, aggregate
    L = build_leaves(scope)
    mx = max(aggregate(L, d).V.abs().max() for d in scope.dims)
    return float(max(mx, 0.05 * scope.budget.budget.sum()))


def period_bounds(s):
    """First and last day of the scope's current period (from the scope, else from its postings)."""
    if s.start and s.end:
        return s.start, s.end
    d = pd.to_datetime(s.cy.date)
    return d.min().strftime("%Y-%m-%d"), d.max().strftime("%Y-%m-%d")


def inject(scope, itype, m, rng, other_pool=None, base=None):
    s = scope.copy()
    cy, py = s.cy, s.py
    B = s.budget.budget.sum()
    delta = m * (base if base is not None else B)
    ps, pe = period_bounds(s)
    if s.kind == "expense":
        vend = cy[cy.amount > 0].groupby("vendor").agg(n=("amount", "size"), a=("amount", "sum"))
        pyv = py.groupby("vendor").amount.size()
        if itype == "RATE":
            c = vend[(vend.n >= 3) & (vend.a >= delta / 1.5)]
            if not len(c): return None
            v = rng.choice(c.index); msk = (cy.vendor == v) & (cy.amount > 0)
            p = delta / cy.loc[msk, "amount"].sum()
            deltas = (cy.loc[msk, "amount"] * p).values
            cy.loc[msk, "amount"] *= (1 + p)
            gold = dict(entities={v}, txns=list(cy.loc[msk, "txn_id"]), deltas=list(deltas), period="cy")
        elif itype == "VOLUME":
            c = vend[(vend.n >= 3) & (vend.a >= delta / 3)]
            if not len(c): return None
            v = rng.choice(c.index); src = cy[(cy.vendor == v) & (cy.amount > 0)]
            picks, tot = [], 0.0
            while tot < delta and len(picks) < 60:
                r = src.iloc[rng.integers(len(src))]; picks.append(r.name); tot += r.amount
            new = src.loc[picks].copy()
            new = _new_rows(new, 0, "PNV", rng, doc=[str(9000000 + rng.integers(99999)) for _ in picks],
                            invoice=[f"INV{rng.integers(10**6, 10**7)}" for _ in picks],
                            date=_jitter_dates(rng.choice(pd.date_range(ps, pe).strftime("%Y-%m-%d"), len(picks)), rng, 0, 0, ps, pe))
            new["inv_date"] = new.date
            gold = dict(entities={v}, txns=list(new.txn_id), deltas=list(new.amount), period="cy")
            s.cy = pd.concat([cy, _retext(new, "expense")], ignore_index=True)
        elif itype == "DUPLICATE":
            c = cy[(cy.amount >= 0.25 * delta) & (cy.amount <= 1.2 * delta) & (cy.invoice.str.len() > 0)]
            if not len(c): return None
            v = rng.choice(c.vendor.unique()); cc = c[c.vendor == v].sample(frac=1, random_state=int(rng.integers(1e9)))
            picks, tot = [], 0.0
            for r in cc.itertuples():
                if len(picks) == 3 or tot >= 0.6 * delta: break
                picks.append(r.Index); tot += r.amount
            new = cy.loc[picks].copy()
            new = _new_rows(new, 0, "PND", rng, doc=[str(9100000 + rng.integers(99999)) for _ in picks],
                            date=_jitter_dates(new.date.values, rng, 0, 10, ps, pe), doctype="Voucher")
            gold = dict(entities={v}, txns=list(new.txn_id), deltas=list(new.amount), period="cy")
            s.cy = pd.concat([cy, _retext(new, "expense")], ignore_index=True)
        elif itype == "ONE_OFF":
            c = vend[vend.n >= 2]
            if not len(c): return None
            v = rng.choice(c.index); base = cy[cy.vendor == v].iloc[[0]].copy()
            new = _new_rows(base, 0, "PNO", rng, amount=round(delta, 2), doc=str(9200000 + rng.integers(99999)),
                            invoice=f"INV{rng.integers(10**6, 10**7)}", doctype="Voucher",
                            date=rng.choice(pd.date_range(ps, pe).strftime("%Y-%m-%d")))
            new["inv_date"] = new.date
            gold = dict(entities={v}, txns=list(new.txn_id), deltas=[delta], period="cy")
            s.cy = pd.concat([cy, _retext(new, "expense")], ignore_index=True)
        elif itype == "MISPOST":
            if other_pool is None: return None
            known = set(cy.vendor) | set(py.vendor)
            op = other_pool[(~other_pool.vendor.isin(known)) & (other_pool.amount > 0)]
            ov = op.groupby("vendor").agg(n=("amount", "size"), a=("amount", "sum"))
            c = ov[(ov.n >= 2) & (ov.a >= 0.6 * delta) & (ov.a <= 20 * delta)]
            c = c[~c.index.str.contains("Payroll|UNKNOWN", case=False)]
            if not len(c): return None
            v = rng.choice(c.index); src = op[op.vendor == v].sample(frac=1, random_state=int(rng.integers(1e9)))
            picks, tot = [], 0.0
            for r in src.itertuples():
                if tot >= delta or len(picks) >= 40: break
                picks.append(r.Index); tot += r.amount
            new = _new_rows(src.loc[picks].copy(), 0, "PNM", rng)
            gold = dict(entities={v}, txns=list(new.txn_id), deltas=list(new.amount), period="cy")
            s.cy = pd.concat([cy, _retext(new, "expense")], ignore_index=True)
        elif itype == "UNDERSPEND":
            c = vend[(vend.a >= 0.5 * delta) & (vend.a <= 3 * delta)]
            c = c[c.index.isin(pyv[pyv >= 2].index)]
            if not len(c): return None
            v = rng.choice(c.index); a = cy.loc[cy.vendor == v, "amount"].sum()
            s.cy = cy[cy.vendor != v].reset_index(drop=True)
            pv = py[py.vendor == v]
            gold = dict(entities={v}, txns=list(pv.txn_id), deltas=list(pv.amount.clip(lower=0)), period="py")
            delta = -a
        else:
            raise ValueError(itype)
    else:
        if itype == "PRICE":
            # customer-specific price concession (or surcharge) on all of the customer's lines
            cu = cy[cy.customer != "CGUEST"].groupby("customer").agg(n=("qty", "size"), a=("amount", "sum"))
            c = cu[(cu.n >= 3) & (cu.a >= delta / 0.5)]
            if not len(c):
                c = cu[cu.n >= 3].sort_values("a").tail(1)
                if not len(c) or c.a.iat[0] < delta: return None
            cust = rng.choice(c.index); msk = cy.customer == cust
            d = min(0.5, delta / cy.loc[msk, "amount"].sum()); delta = d * cy.loc[msk, "amount"].sum()
            sign = -1 if rng.random() < 0.75 else 1
            old = cy.loc[msk, "amount"].values.copy()
            cy.loc[msk, "price"] = (cy.loc[msk, "price"] * (1 + sign * d)).round(2)
            cy.loc[msk, "amount"] = cy.loc[msk, "qty"] * cy.loc[msk, "price"]
            s.cy = _retext(cy, "revenue")
            gold = dict(entities={cust, cust[1:]}, txns=list(cy.loc[msk, "txn_id"]),
                        deltas=list(np.abs(cy.loc[msk, "amount"].values - old)), period="cy")
            delta = sign * delta
        elif itype == "VOLUME":
            cu = cy[cy.customer != "CGUEST"].groupby("customer").agg(n=("qty", "size"), a=("amount", "sum"))
            c = cu[(cu.n >= 3) & (cu.a >= delta / 4)]
            if not len(c): return None
            cust = rng.choice(c.index); src = cy[cy.customer == cust]
            picks, tot = [], 0.0
            while tot < delta and len(picks) < 120:
                r = src.iloc[rng.integers(len(src))]; picks.append(r.name); tot += r.amount
            new = src.loc[picks].copy()
            invs = [f"N{rng.integers(700000, 799999)}" for _ in range(3)]
            new = _new_rows(new, 0, "RNV", rng, invoice=[invs[i % 3] for i in range(len(picks))],
                            date=_jitter_dates(new.date.values, rng, -5, 5, ps, pe))
            new["doc"] = new.invoice
            gold = dict(entities={cust, cust[1:]}, txns=list(new.txn_id), deltas=list(new.amount), period="cy")
            s.cy = pd.concat([cy, _retext(new, "revenue")], ignore_index=True)
        elif itype == "DUPLICATE":
            inv = cy[cy.customer != "CGUEST"].groupby("invoice").amount.sum()
            c = inv[(inv >= 0.4 * delta) & (inv <= 1.6 * delta)]
            if not len(c): return None
            iv = rng.choice(c.index); new = cy[cy.invoice == iv].copy()
            new = _new_rows(new, 0, "RND", rng)
            cust = new.customer.iat[0]
            gold = dict(entities={cust, cust[1:], iv}, txns=list(new.txn_id), deltas=list(new.amount), period="cy")
            s.cy = pd.concat([cy, _retext(new, "revenue")], ignore_index=True)
        elif itype == "ONE_OFF":
            bp = s.budget.set_index("product")
            c = bp[bp.bprice >= 0.5]
            if not len(c): return None
            prod = rng.choice(c.index); price = float(round(c.loc[prod, "bprice"], 2))
            cust = rng.choice(cy[cy.customer != "CGUEST"].customer.unique()) if (cy.customer != "CGUEST").any() else "CGUEST"
            base = cy.iloc[[0]].copy()
            q = max(1, int(round(delta / price)))
            invn = f"N{rng.integers(800000, 899999)}"
            new = _new_rows(base, 0, "RNO", rng, product=prod, customer=cust, qty=float(q), price=price,
                            invoice=invn, doc=invn,
                            date=rng.choice(pd.date_range(ps, pe).strftime("%Y-%m-%d")))
            new["amount"] = new.qty * new.price
            gold = dict(entities={prod, prod.split(" ", 1)[0], cust, cust[1:]}, txns=list(new.txn_id),
                        deltas=list(new.amount), period="cy")
            s.cy = pd.concat([cy, _retext(new, "revenue")], ignore_index=True)
        elif itype == "LOST":
            cu = cy[cy.customer != "CGUEST"].groupby("customer").amount.sum()
            pyc = set(py.customer)
            c = cu[(cu >= 0.5 * delta) & (cu <= 3 * delta) & cu.index.isin(pyc)]
            if not len(c): return None
            cust = rng.choice(c.index); a = cu[cust]
            s.cy = cy[cy.customer != cust].reset_index(drop=True)
            pv = py[py.customer == cust]
            gold = dict(entities={cust, cust[1:]}, txns=list(pv.txn_id),
                        deltas=list(pv.amount * (1 + s.growth)), period="py")
            delta = -a
        else:
            raise ValueError(itype)
    s.cy = s.cy.reset_index(drop=True)
    gold.update(type=itype, delta=float(delta) if itype not in ("RATE",) else float(delta), m=m)
    return s, gold
