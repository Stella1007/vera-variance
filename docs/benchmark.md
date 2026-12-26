# VarBench and baselines

## VarBench

A VarBench task injects **one controlled driver** into a real scope and records its ground truth: type, entity
names, the evidence postings and their variance deltas, and whether the evidence lives in the current or the prior
period. The scope's natural variance remains as a distractor, so a method must find the injected driver among real
ones.

| ledger kind | driver types |
|---|---|
| expense | `RATE` (price increase of a vendor), `VOLUME` (more payments), `DUPLICATE` (an invoice paid twice), `ONE_OFF` (an exceptional payment), `MISPOST` (another unit's vendor booked here), `UNDERSPEND` (a recurring vendor stops) |
| revenue | `PRICE` (customer-specific concession or surcharge), `VOLUME`, `DUPLICATE` (invoice lines booked twice), `ONE_OFF` (an exceptional order), `LOST` (a customer stops buying) |

Magnitudes are drawn relative to the largest natural driver of the scope (`m ∈ [0.7, 1.5]` in the paper).

```python
from vera.bench import build_tasks, evaluate_localiser
tasks = build_tasks(ledger.scopes(), n_tasks=200, seed=1)     # misposting needs other_pool=postings of other units
results = evaluate_localiser(tasks, "TAVS", affinity=ledger.affinity)
results.groupby("type").mean(numeric_only=True)
```

The paper's benchmark (1,000 tasks on the Pittsburgh ledger and UCI Online Retail II, with development, held-out
test and scope-disjoint splits) is built by `experiments/build_tasks.py` and `experiments/build_disjoint.py`.

## Metrics (`vera.bench.metrics`)

| group | metrics |
|---|---|
| localisation | Hit@k, MRR, type accuracy, typed Hit@k (driver found *and* correctly typed) |
| evidence | precision, gold hit, VER (variance-weighted recall of the injected variance), SAR |
| explanation | FCA (field-level claim accuracy), VXR (valid explanation rate), DIR (direction accuracy), DH (names the injected driver), TYP (states its type), Cit-hit (cites a gold posting), TRC (traceability) |

## Baselines (`vera.baselines`)

| baseline | stage | reference |
|---|---|---|
| TopContrib (+CT) | localisation | largest absolute contribution per dimension value |
| Adtributor (+CT) | localisation | Bhagwan et al., NSDI 2014 |
| TRACE-Residual (+CT) | localisation | cross-fitted conditional residuals, after Chen, Zhang & Han (2023) |
| BM25, TopAmount, Cond-TopAmount, Cond-BM25 | retrieval | question-based and driver-conditioned rankers |
| PIPE-RAG-Ledger | retrieval | structured hybrid retrieval with facet matching, after Zhao et al. (2026) |
| Direct, RAG-BM25, RCA-LLM | explanation | prompting baselines (`vera.explain.methods`) |
| VA-NSF-Variance | explanation | verifier–actor neuro-symbolic framework with an ASP verifier, after Qin et al. (2026) |

"+CT" applies VERA's common post-hoc typing to a baseline's drivers, so that attribution can be compared under the
same typing.
