# API reference

## `vera.VERA`

```python
VERA(llm=None, k=10, max_drivers=5, theta=0.5, rho=0.8, verify=True, max_tokens=200)
```

| method | returns |
|---|---|
| `analyze(scope, affinity=None)` | `VarianceAnalysis` (deterministic, no LLM) |
| `explain(scope_or_analysis, question=None, affinity=None)` | `Explanation` |
| `ask(scope_or_analysis, question, mode="intent")` | `Answer`; `mode="free"` needs an LLM |

## Results

**`VarianceAnalysis`**: `scope`, `budget`, `actual`, `variance`, `variance_pct`, `direction`, `drivers`
(list of `Driver`), `evidence` (list of `EvidenceItem`), `card` (the evidence card text), `flags` (control-test
findings), `leaves` (decomposition table); methods `to_dict()`, `to_markdown()`, `drivers_frame()`,
`evidence_frame()`.

**`Driver`**: `tag` (`E1` ...), `label`, `values` (`{dimension: value}`), `source` (`element` or `control`),
`type`, `type_label`, `variance`, `share`, `direction`, `budget`, `actual`, `rate_component`,
`volume_component`, `control_findings`.

**`EvidenceItem`**: `tag` (`T1` ...), `txn_id`, `supports` (driver tag), `period` (`current`/`prior`), `date`,
`budget_line`, `counterparty`, `amount`, `responsibility`, `quantity`, `price`.

**`Explanation`**: `text` (verified, with citations), `plain_text`, `raw` (model output), `analysis`, `question`,
`backend`, `verification` (`claims_supported`, `repairs`, `completions`, `removed`, `detail`, `log`), `usage`;
methods `to_dict()`, `to_json()`, `to_markdown()`.

**`Answer`**: `question`, `intent`, `text`, `raw`, `mode`, `backend`.

## Ledgers

| object | purpose |
|---|---|
| `LedgerSchema`, `BudgetSchema` | column mappings (`from_dict` for JSON configs) |
| `Ledger(postings, schema, budget=None, budget_schema=None, prior="previous", growth=0.05)` | `units`, `periods`, `prior_of()`, `scope()`, `scopes()`, `affinity`, `read_csv()` |
| `from_frames(...)` | shortcut for `Ledger(...).scopes()` |
| `Scope` | the data model (`validate()`, `copy()`) |
| `AffinityIndex.from_frame(df, period, counterparty, unit, amount)` | cross-unit history for the misposting test |

## Control tests

`register_control(name, fn, kinds=("expense", "revenue"), label=None)`, `unregister_control(name)`,
`registered_controls()`.

## LLM backends

`get_llm(spec)`, `LLM` (base class), `CallableLLM(fn)`, `ScriptedLLM(answers)`,
`vera.llm.LlamaCppLLM(model_path, n_ctx=4096, n_threads=None, seed=0)`,
`vera.llm.OpenAICompatibleLLM(model, base_url=None, api_key=None, seed=0, timeout=120)`.

## Lower-level modules

| module | contents |
|---|---|
| `vera.attribution` | `build_leaves`, `aggregate`, `direction_label`, `rule_flags`, `tavs`, `type_drivers`, `common_typing` |
| `vera.evidence` | `esr`, `quotas`, `responsibility`, card builders (`totals`, `header`, `driver_block`, `txn_block`) |
| `vera.explain` | `methods` (prompts for VERA, ablations and baselines), `claims`, `verify`, `template`, `qa` |
| `vera.bench` | `inject`, `materiality_base`, `build_tasks`, `evaluate_localiser`, `metrics`, `noise` |
| `vera.baselines` | `localisation`, `retrieval`, `trace_residual`, `va_nsf` |
| `vera.ledger.presets` | loaders for the paper's datasets |
