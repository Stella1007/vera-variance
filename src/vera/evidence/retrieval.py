"""Evidence retrieval.

ESR (Evidence-Sufficient Retrieval, ours): for each localised driver, rank candidate
transactions by their component-aware variance responsibility x_t and take the shortest prefix
whose cumulative responsibility reaches rho*|g_driver| (cardinality-minimal for non-negative x_t),
under a global evidence budget split across drivers in proportion to |g|.  Decreases are
supported with counterfactual (prior-period) evidence.
Baselines: BM25 (Robertson & Zaragoza 2009), dense bi-encoder (BGE-small), top-|amount|,
and localisation-then-top-amount (used by the RCA+LLM baseline).
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

_tok = re.compile(r"[a-z0-9]+")


def tokenize(s):
    return _tok.findall(str(s).lower())


def pool(scope):
    a = scope.cy.assign(per="cy"); b = scope.py.assign(per="py")
    return pd.concat([a, b], ignore_index=True)


def bm25_retrieve(scope, query, k=10):
    P = pool(scope)
    from rank_bm25 import BM25Okapi            # optional dependency (baselines extra)
    bm = BM25Okapi([tokenize(t) for t in P.text])
    s = bm.get_scores(tokenize(query))
    idx = np.argsort(-s)[:k]
    return [(P.txn_id.iat[i], P.per.iat[i], float(s[i])) for i in idx]


class Dense:
    def __init__(self, cache, threads=1):
        self.cache = cache   # dict text -> vector
        self._threads = threads
        self._m = None

    @property
    def m(self):
        if self._m is None:
            from fastembed import TextEmbedding
            self._m = TextEmbedding("BAAI/bge-small-en-v1.5", threads=self._threads)
        return self._m

    def embed(self, texts):
        miss = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if miss:
            for t, v in zip(miss, self.m.embed(miss, batch_size=256)):
                self.cache[t] = np.asarray(v, dtype=np.float32)
        return np.stack([self.cache[t] for t in texts])

    def retrieve(self, scope, query, k=10):
        P = pool(scope)
        E = self.embed(list(P.text))
        q = self.embed(["Represent this sentence for searching relevant passages: " + query])[0]
        s = E @ q
        idx = np.argsort(-s)[:k]
        return [(P.txn_id.iat[i], P.per.iat[i], float(s[i])) for i in idx]


def topamount_retrieve(scope, k=10):
    c = scope.cy.reindex(scope.cy.amount.abs().sort_values(ascending=False).index)[:k]
    return [(t, "cy", float(a)) for t, a in zip(c.txn_id, c.amount)]


def _driver_mask(df, drv):
    m = np.ones(len(df), bool)
    for d, v in drv["values"].items():
        m &= (df[d].values == v)
    return m


def rca_topamount(scope, drivers, k=10):
    out, seen = [], set()
    per = max(1, k // max(1, len(drivers)))
    for drv in drivers:
        sub = scope.cy[_driver_mask(scope.cy, drv)]
        sub = sub.reindex(sub.amount.abs().sort_values(ascending=False).index)[:per]
        for t, a in zip(sub.txn_id, sub.amount):
            if t not in seen:
                out.append((t, "cy", float(a))); seen.add(t)
    return out[:k]


def responsibility(scope, L, drv, typed=True):
    """Return DataFrame [txn_id, per, x] of candidate evidence for one driver."""
    cy, py = scope.cy, scope.py
    g = drv["g"]
    if drv["kind"] == "rule":
        sub = cy[cy.txn_id.isin(drv["txns"])]
        return pd.DataFrame({"txn_id": sub.txn_id, "per": "cy", "x": sub.amount.clip(lower=0)})
    # increases are explained by current-period postings; decreases by what did not recur
    inc = g > 0
    if not typed:
        if inc:
            sub = cy[_driver_mask(cy, drv)]
            return pd.DataFrame({"txn_id": sub.txn_id, "per": "cy", "x": sub.amount.clip(lower=0)})
        sub = py[_driver_mask(py, drv)]
        return pd.DataFrame({"txn_id": sub.txn_id, "per": "py", "x": sub.amount.clip(lower=0)})
    t = drv.get("type")
    sub = cy[_driver_mask(cy, drv)].copy()
    d0 = scope.dims[0]
    if scope.kind == "revenue":
        bp = scope.budget.set_index("product").bprice
        sub["bp"] = sub["product"].map(bp).fillna(sub.price)
        if t == "PRICE":
            x = (sub.price - sub.bp) * sub.qty * (1 if inc else -1)
            return pd.DataFrame({"txn_id": sub.txn_id, "per": "cy", "x": x.clip(lower=0)})
        if inc:
            x = sub.qty * sub.bp
            fl = set(drv.get("flag_txns", []))
            x = x + sub.txn_id.isin(fl) * x.max()
            return pd.DataFrame({"txn_id": sub.txn_id, "per": "cy", "x": x.clip(lower=0)})
        ps = py[_driver_mask(py, drv)]
        cyc = set(sub["customer"]) if "customer" in sub else set()
        w = np.where(ps.customer.isin(cyc), 0.5, 1.0)           # non-recurring purchases first
        return pd.DataFrame({"txn_id": ps.txn_id, "per": "py", "x": ps.amount * (1 + scope.growth) * w})
    # expense ledgers
    lv = L.iloc[drv["leaves"]]
    bbar = dict(zip(zip(lv[d0], lv[scope.dims[1]]), lv.bbar))
    if inc:
        fl = set(drv.get("flag_txns", []))
        if t == "RATE":
            b = np.array([bbar.get((a, v), 0.0) for a, v in zip(sub[d0], sub[scope.dims[1]])])
            x = sub.amount - b
        else:
            x = sub.amount.copy()
        x = x + sub.txn_id.isin(fl) * max(x.max(), 0)
        return pd.DataFrame({"txn_id": sub.txn_id, "per": "cy", "x": x.clip(lower=0)})
    ps = py[_driver_mask(py, drv)]
    cyv = set(sub.vendor)
    w = np.where(ps.vendor.isin(cyv), 0.5, 1.0)
    return pd.DataFrame({"txn_id": ps.txn_id, "per": "py", "x": ps.amount.clip(lower=0) * w})


def quotas(drivers, k):
    """Largest-remainder apportionment of the evidence budget k over drivers, proportional to |g|,
    with at least one item per driver while k allows; sum(quota) == min(k, ...) <= k."""
    n = len(drivers)
    if n == 0:
        return np.zeros(0, int)
    w = np.array([abs(d["g"]) for d in drivers], float)
    w = w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)
    q = np.zeros(n, int)
    if n >= k:
        q[np.argsort(-w)[:k]] = 1
        return q
    raw = w * k
    q = np.maximum(1, np.floor(raw)).astype(int)
    while q.sum() > k:                         # remove from the most over-allocated driver
        over = np.where(q > 1, q - raw, -np.inf)
        q[int(np.argmax(over))] -= 1
    while q.sum() < k:                         # largest remainder
        q[int(np.argmax(raw - q))] += 1
    return q


def esr(scope, L, drivers, k=10, rho=0.8, typed=True, fill=False):
    """Evidence-Sufficient Retrieval.  Responsibilities are non-negative (x = max(0, sgn(g) c));
    per driver the descending prefix is taken until rho*|g| is reached or the quota binds."""
    if not drivers:
        return []
    quota = quotas(drivers, k)
    out, seen, rest = [], set(), []
    for j, drv in enumerate(drivers):
        R = responsibility(scope, L, drv, typed)
        R = R.assign(x=R.x.clip(lower=0)).sort_values("x", ascending=False, kind="mergesort")
        R = R[R.x > 0]
        rest.append(R)
        target, acc, take = rho * abs(drv["g"]), 0.0, 0
        for r in R.itertuples():
            if take >= quota[j] or acc >= target:
                break
            if r.txn_id in seen:
                continue
            out.append((r.txn_id, r.per, float(r.x), j)); seen.add(r.txn_id); acc += r.x; take += 1
    if fill:                       # complete every driver's quota, then use any remaining budget in rank order
        for limit in (quota, None):
            for j, R in enumerate(rest):
                have = sum(1 for o in out if o[3] == j)
                for r in R.itertuples():
                    if len(out) >= k or (limit is not None and have >= limit[j]):
                        break
                    if r.txn_id not in seen:
                        out.append((r.txn_id, r.per, float(r.x), j)); seen.add(r.txn_id); have += 1
    return out[:k]


# ------------------------------------------------------------ driver-conditioned retrieval
def _cand_frame(scope, L, drv, typed=True):
    """Candidate postings of a driver (the same candidate set ESR ranks), with their ledger rows."""
    R = responsibility(scope, L, drv, typed)
    return R[["txn_id", "per", "x"]].merge(_pool_cached(scope), on=["txn_id", "per"], how="inner")


_POOL = {}


def _pool_cached(scope):
    key = id(scope.cy)
    if key not in _POOL:
        if len(_POOL) > 4:
            _POOL.clear()
        _POOL[key] = pool(scope)
    return _POOL[key]


def _driver_query(scope, drv):
    from ..evidence.card import TYPE_LABEL
    ent = " ".join(f"{d} {v}" for d, v in drv["values"].items())
    lab = TYPE_LABEL.get(drv.get("type", "UNTYPED"), "")
    way = "increase current period" if drv["g"] > 0 else "decrease prior period did not recur"
    return f"{ent} {lab} {way}"


def conditioned(scope, L, drivers, k=10, ranker="topamount", typed=True, fill=True, flags=None):
    """Driver-conditioned retrieval with a shared candidate set and shared quotas; only the
    ranking function differs (topamount | bm25 | pipe | esr)."""
    if ranker == "esr":
        return esr(scope, L, drivers, k=k, typed=typed, fill=fill)
    if not drivers:
        return []
    quota = quotas(drivers, k)
    out, seen, rest = [], set(), []
    flag_rule = dict(zip(flags.txn_id, flags.rule)) if flags is not None and len(flags) else {}
    for j, drv in enumerate(drivers):
        C = _cand_frame(scope, L, drv, typed)
        if not len(C):
            rest.append([]); continue
        if ranker == "topamount":
            order = list(np.argsort(-C.amount.abs().values, kind="mergesort"))
        elif ranker == "bm25":
            from rank_bm25 import BM25Okapi
            bm = BM25Okapi([tokenize(t) for t in C.text])
            order = list(np.argsort(-bm.get_scores(tokenize(_driver_query(scope, drv))), kind="mergesort"))
        elif ranker == "pipe":
            order = pipe_rank(scope, drv, C, flag_rule, quota[j])
        else:
            raise ValueError(ranker)
        ids = [(C.txn_id.iat[i], C.per.iat[i]) for i in order]
        rest.append(ids)
        take = 0
        for t, per in ids:
            if take >= quota[j]:
                break
            if t in seen:
                continue
            out.append((t, per, 0.0, j)); seen.add(t); take += 1
    if fill:
        for j, ids in enumerate(rest):
            for t, per in ids:
                if len(out) >= k:
                    break
                if t not in seen:
                    out.append((t, per, 0.0, j)); seen.add(t)
    return out[:k]


def esr_explain(scope, L, drv, typed=True):
    """Responsibility table of one driver (for inspection)."""
    return responsibility(scope, L, drv, typed)


# ------------------------------------------------------------ PIPE-RAG-Ledger (baseline)
PIPE_W = (0.42, 0.28, 0.30)            # word TF-IDF, char TF-IDF, facet match (Zhao et al. 2026)
FACET_W = {"acct": 0.25, "cpty": 0.35, "period": 0.20, "control": 0.20}


_PIPE = {}


def pipe_rank(scope, drv, C, flag_rule, q, lam=0.8, shortlist=20, initial=100):
    """Typed-card hybrid retrieval: S = .42 word-TFIDF(1,2) + .28 char-TFIDF(3,5) + .30 facet match,
    MMR (lambda=.8) over a shortlist, then exact-attribute reranking of the selected cards."""
    key = (id(scope.cy), tuple(sorted(map(str, drv["values"].items()))), drv.get("type"), round(drv["g"], 2), len(C))
    if key not in _PIPE:
        if len(_PIPE) > 64:
            _PIPE.clear()
        _PIPE[key] = _pipe_scores(scope, drv, C, flag_rule, shortlist, initial)
    S, facets, init, short, sim = _PIPE[key]
    sel = []
    cand = list(range(len(short)))
    while cand and len(sel) < max(q, 1):
        best, bv = None, -np.inf
        for c in cand:
            red = max((sim[c, s] for s in sel), default=0.0)
            v = lam * S[short[c]] - (1 - lam) * red
            if v > bv:
                best, bv = c, v
        sel.append(best); cand.remove(best)
    chosen = [short[c] for c in sel]
    chosen.sort(key=lambda i: (-facets[i], -S[i]))           # exact-attribute reranking
    cs, ini = set(chosen), set(init)
    return chosen + [i for i in init if i not in cs] + [i for i in range(len(S)) if i not in ini]


def _pipe_scores(scope, drv, C, flag_rule, shortlist, initial):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    query = _driver_query(scope, drv)
    docs = list(C.text)
    Ww = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(docs + [query])
    Wc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(docs + [query])
    Xw, qw = Ww.transform(docs), Ww.transform([query])
    Xc, qc = Wc.transform(docs), Wc.transform([query])
    sw = cosine_similarity(Xw, qw).ravel(); sc = cosine_similarity(Xc, qc).ravel()
    d0, d1 = scope.dims
    want = {}
    if d0 in drv["values"]:
        want["acct"] = (d0, drv["values"][d0])
    if d1 in drv["values"]:
        want["cpty"] = (d1, drv["values"][d1])
    want["period"] = "cy" if drv["g"] > 0 else "py"
    want["control"] = drv.get("type") if drv.get("kind") == "rule" or drv.get("type") in ("DUPLICATE", "ONE_OFF", "MISPOST") else None
    facets = []
    for r in C.itertuples():
        num = den = 0.0
        for f, w in FACET_W.items():
            if f not in want or want[f] is None:
                continue
            den += w
            if f in ("acct", "cpty"):
                num += w * (getattr(r, want[f][0]) == want[f][1])
            elif f == "period":
                num += w * (r.per == want["period"])
            else:
                num += w * (flag_rule.get(r.txn_id) == want["control"])
        facets.append(num / den if den else 0.0)
    facets = np.array(facets)
    S = PIPE_W[0] * sw + PIPE_W[1] * sc + PIPE_W[2] * facets
    init = list(np.argsort(-S, kind="mergesort")[:initial])
    short = init[:shortlist]
    sim = cosine_similarity(Xw[short]) if short else None
    return S, facets, init, short, sim
