# Command line

```text
vera demo     [--ledger expense|revenue] [--unit U] [--period P] [--llm SPEC] [--format markdown|json|text]
vera schema   [--kind expense|revenue]
vera scopes   POSTINGS --schema S.json [--budget B] [--format table|csv|json] [--out FILE]
vera analyze  POSTINGS --schema S.json [--budget B] [--unit U] [--period P] [--format markdown|json|card] [--out FILE]
vera explain  POSTINGS --schema S.json [--budget B] [--unit U] [--period P] [--llm SPEC] [--question Q]
              [--format markdown|json|text] [--out FILE]
vera ask      POSTINGS --schema S.json [--budget B] [--unit U] [--period P] [--llm SPEC] [--mode intent|free] QUESTION
```

Common options: `-k` (evidence budget, default 10), `--drivers` (number of drivers, default 5),
`--max-tokens` (generation budget, default 200). Postings and budgets can be CSV or parquet files.

## Schema file

```json
{
  "ledger": {"kind": "expense", "date": "posting_date", "amount": "amount", "budget_line": "gl_account",
             "counterparty": "supplier", "unit": "department", "freq": "Y",
             "doc": "document_no", "invoice": "invoice_no", "invoice_date": "invoice_date", "currency": "$"},
  "budget": {"budget_line": "gl_account", "amount": "budget", "unit": "department", "period": "fiscal_year"},
  "prior": "previous",
  "growth": 0.05
}
```

`ledger` holds the `LedgerSchema` fields and `budget` the `BudgetSchema` fields (see
[custom-ledgers.md](custom-ledgers.md)); `budget` is used only with `--budget`. `vera schema --kind revenue` prints a
template for a sales ledger without a budget table (plan = same month last year + 5 %).

## Examples

```bash
vera schema --kind expense > schema.json
vera scopes postings.csv --schema schema.json --budget budget.csv --format csv --out scopes.csv
vera analyze postings.csv --schema schema.json --budget budget.csv --unit Parks --period 2024 --format card
vera explain postings.csv --schema schema.json --budget budget.csv --unit Parks --period 2024 \
     --llm llama-cpp:models/qwen1.5b.gguf --out parks_2024.md
vera ask postings.csv --schema schema.json --budget budget.csv --unit Parks --period 2024 \
     --llm openai:gpt-4o-mini "Which suppliers pushed Parks over budget?"
```
