"""Architecture figure (Fig. 1)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import RESULTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis("off")
fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
def box(x, y, w, h, title, lines, fc="#eef4fc", ec="#257de0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.4, weight="bold", color="#122")
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 5.6 - i * 2.75, l, ha="center", va="top", fontsize=6.0, color="#333")
def arr(x1, y1, x2, y2, **kw):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.1, color=kw.get("c", "#555"), ls=kw.get("ls", "-")))
H = 19
box(0.5, 26, 15, H, "Inputs", ["General ledger", "(current and prior", "period postings)", "Budget lines", "Question q"], "#f4f4f4", "#888")
box(19.5, 26, 19.5, H, "1  Accounting rules", ["Budget-to-leaf allocation", "Rate/volume or price/", "volume/mix identities", "Control tests: duplicate,", "affinity, one-off"])
box(43, 26, 17, H, "2  TAVS", ["Typed additive search", "on (element, component)", "residuals + rule-induced", "candidates; specificity", "refinement; typing"])
box(64, 26, 16, H, "3  ESR", ["Largest-remainder", "quotas; non-negative", "responsibility x_t;", "sufficient prefix (ρ|g|)", "+ counterfactual evidence"])
box(84, 26, 15.5, H, "Evidence card", ["[E0] totals", "[E1..EK] typed", "drivers", "[T1..Tk] ledger", "postings"], "#fff7ec", "#f47230")
box(62, 2, 22, H, "4  On-premise LLM", ["Pointer-grounded", "generation: cite [E#][T#]", "and copy card numbers", "(quantised on-premise", "LLM, CPU)"], "#fff7ec", "#f47230")
box(33, 2, 24, H, "5  Verify and repair", ["Claims c = (e, f, v, d, S)", "Entity/field/value/evidence", "check; citation, field,", "entity, rounding, sign repair", "Final re-verification"])
box(0.5, 2, 27.5, H, "Traceable explanation", ["Retained numerals match", "the stated field of a", "cited card item;", "sentences linked to", "drivers and postings"], "#eaf7f2", "#00b894")
for x1, x2 in ((16, 19.2), (39.3, 42.7), (60.3, 63.7), (80.3, 83.7)):
    arr(x1, 35.5, x2, 35.5)
arr(91.5, 25.6, 79, 21.4)
arr(61.7, 11.5, 57.3, 11.5); arr(32.7, 11.5, 28.3, 11.5)
arr(85, 26.0, 55, 21.4, c="#9a9a9a", ls="--")
ax.text(64.5, 24.0, "field-value tables", fontsize=5.6, color="#777", ha="center")
os.makedirs(f"{RESULTS}/figs", exist_ok=True)
fig.savefig(f"{RESULTS}/figs/fig_arch.png", dpi=300)
