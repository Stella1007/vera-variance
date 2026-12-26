"""Paper figures (robustness, sensitivity, magnitude, evidence budget) -> results/figs/."""
import sys, os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import RESULTS
R = RESULTS; FIG = f"{R}/figs"; os.makedirs(FIG, exist_ok=True)
C = {"ours": "#257de0", "b1": "#f47230", "b2": "#00b894", "b3": "#f2a600", "b4": "#6a4ce2"}
MK = {"ours": "o", "b1": "s", "b2": "^", "b3": "D", "b4": "v"}
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.edgecolor": "#555555", "axes.titlesize": 9, "legend.fontsize": 7.5})
DSN = {"PGH": "PGH-Ledger (expenditure)", "RETAIL": "UCI-Retail (revenue)"}


def _line(ax, x, y, key, label, lw=1.6):
    ax.plot(x, y, color=C[key], marker=MK[key], ms=4.2, lw=lw if key != "ours" else 2.2, label=label,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3 if key == "ours" else 2)


def fig_ev_k():
    d = pd.read_csv(f"{R}/test/algo_test.csv"); ev = d[d.kind == "ev"]
    meth = [("ESR", "ours", "ESR (ours)"), ("Cond-TopAmount", "b1", "Cond-TopAmount"),
            ("PIPE-RAG-Ledger", "b4", "PIPE-RAG-Ledger"), ("Cond-BM25", "b2", "Cond-BM25"), ("TopAmount", "b3", "TopAmount")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4))
    for j, ds in enumerate(("PGH", "RETAIL")):
        for i, (met, lab) in enumerate((("ev_ver", "Variance-weighted recall (VER)"), ("ev_prec", "Evidence precision"))):
            ax = axes[i, j]
            for m, key, name in meth:
                g = ev[(ev.dataset == ds) & (ev.method == m)].groupby("k")[met].mean()
                _line(ax, g.index, g.values, key, name)
            ax.set_xticks([5, 10, 20]); ax.set_xlabel("Evidence budget k")
            ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(DSN[ds])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{FIG}/fig_ev_k.png", dpi=300); plt.close(fig)


def fig_snr():
    s = pd.read_csv(f"{R}/test/snr.csv"); s = s[s.kind == "loc"]
    meth = [("TAVS", "ours", "TAVS (ours)"), ("TopContrib", "b1", "TopContrib"), ("TRACE", "b2", "TRACE-Residual"),
            ("Adtributor", "b3", "Adtributor")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, ds in zip(axes, ("PGH", "RETAIL")):
        for m, key, name in meth:
            g = s[(s.dataset == ds) & (s.method == m)].groupby("m").mrr.mean()
            _line(ax, g.index, g.values, key, name)
        ax.set_title(DSN[ds]); ax.set_xlabel("Injected magnitude m (× largest natural driver)"); ax.set_ylabel("MRR")
        ax.set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"{FIG}/fig_snr.png", dpi=300); plt.close(fig)


def fig_robust():
    r = pd.read_csv(f"{R}/test/robust_test.csv")
    loc = r[r.kind == "loc"]
    kinds = [("budget", "Budget noise"), ("names", "Name corruption"), ("metadata", "Metadata loss"), ("background", "Background postings")]
    meth = [("TAVS", "ours", "TAVS (ours)"), ("TopContrib", "b1", "TopContrib"), ("TRACE", "b2", "TRACE-Residual"),
            ("Adtributor", "b3", "Adtributor")]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharey="row")
    for i, ds in enumerate(("PGH", "RETAIL")):
        base = loc[(loc.noise == "none") & (loc.dataset == ds)]
        for j, (k, lab) in enumerate(kinds):
            ax = axes[i, j]
            sub = loc[(loc.noise == k) & (loc.dataset == ds)]
            for m, key, name in meth:
                g = pd.concat([base[base.method == m].assign(level=0.0), sub[sub.method == m]]).groupby("level").mrr.mean()
                _line(ax, g.index, g.values, key, name, lw=1.4)
            ax.set_ylim(0, 1); ax.set_xticks([0, 0.1, 0.2, 0.4])
            if i == 0:
                ax.set_title(lab)
            if i == 1:
                ax.set_xlabel("Perturbation level")
            if j == 0:
                ax.set_ylabel(f"MRR, {ds if ds == 'PGH' else 'Retail'}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{FIG}/fig_robust.png", dpi=300); plt.close(fig)


def fig_sens():
    s = pd.read_csv(f"{R}/test/sens_dev.csv")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    specs = [("theta", "Refinement threshold θ", "TAVS", "mrr"), ("w_rule", "Rule weight w_rule", "TAVS", "mrr"),
             ("eps", "Stopping threshold ε", "TAVS", "mrr"), ("rho", "Sufficiency ρ", "ESR-min", "ev_ver")]
    for ax, (p, lab, m, met) in zip(axes, specs):
        sub = s[(s.param == p) & (s.method == m)]
        for ds, key in (("PGH", "ours"), ("RETAIL", "b1")):
            g = sub[sub.dataset == ds].groupby("value")[met].mean()
            _line(ax, g.index, g.values, key, "PGH-Ledger" if ds == "PGH" else "UCI-Retail", lw=1.4)
        ax.set_xlabel(lab); ax.set_ylabel("MRR" if met == "mrr" else "ESR-min VER")
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_sens.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    # usage: python make_figures.py [name ...]  (default: every figure)
    names = sys.argv[1:] or [k[4:] for k, v in list(globals().items()) if k.startswith("fig_") and callable(v)]
    for f in names:
        globals()["fig_" + f]()
        print("figure", f)
