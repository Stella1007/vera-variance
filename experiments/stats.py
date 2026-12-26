"""Scope-clustered inference: paired sign-flip permutation tests and cluster-bootstrap CIs.
Tasks injected into the same base scope are not independent, so both procedures resample /
permute at the level of base scopes."""
import numpy as np, pandas as pd


def paired(df, a, b, metric, key="task_id", cluster="base", method_col="method"):
    x = df[df[method_col] == a].set_index(key)
    y = df[df[method_col] == b].set_index(key)
    idx = x.index.intersection(y.index)
    d = pd.DataFrame({"d": x.loc[idx, metric].astype(float) - y.loc[idx, metric].astype(float),
                      "c": x.loc[idx, cluster]}).dropna()
    return d


def cluster_perm(d, n=10000, seed=0):
    """Two-sided sign-flip permutation test on cluster-summed differences."""
    g = d.groupby("c").d.sum().values
    if len(g) == 0 or np.allclose(g, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(g.sum())
    s = rng.choice([-1, 1], size=(n, len(g)))
    null = np.abs((s * g).sum(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1))


def cluster_boot(d, n=5000, seed=0, alpha=0.05):
    """Percentile CI of the mean task-level difference, resampling clusters."""
    rng = np.random.default_rng(seed)
    grp = {c: v.d.values for c, v in d.groupby("c")}
    keys = list(grp)
    if not keys:
        return (np.nan, np.nan, np.nan)
    stats = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        vals = np.concatenate([grp[keys[i]] for i in pick])
        stats.append(vals.mean())
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.d.mean()), float(lo), float(hi)


def compare(df, ours, others, metrics, **kw):
    rows = []
    for o in others:
        for m in metrics:
            d = paired(df, ours, o, m, **kw)
            if not len(d):
                continue
            mean, lo, hi = cluster_boot(d)
            rows.append(dict(ours=ours, other=o, metric=m, n=len(d), clusters=d.c.nunique(), diff=mean,
                             ci_lo=lo, ci_hi=hi, p=cluster_perm(d)))
    return pd.DataFrame(rows)
