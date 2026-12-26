# Concepts

This page describes the stages of the pipeline: the accounting rules, driver search, evidence selection, the
evidence card, verification and question answering.

## Scope

A **scope** is one variance question: one organisational unit (cost centre, department, region ...) over one
period, with

- `cy`: current-period postings (the actuals being explained),
- `py`: prior-period postings (history for budget allocation, control tests and counterfactual evidence),
- `budget`: the budget at the *budget grain* (GL account, cost element, product ...).

Two ledger kinds are supported. Their canonical dimensions are (budget line, counterparty):

| kind | dimensions | budget | favourable when |
|---|---|---|---|
| `expense` | (`account`, `vendor`) | amount per account | actual < budget |
| `revenue` | (`product`, `customer`) | planned quantity and price per product | actual > plan |

[`Ledger`](custom-ledgers.md) builds scopes from any posting table.

## 1. Accounting-rule layer

**Budget allocation.** A budget line is spread over counterparties by the prior-period mix (amount mix for
spending, quantity mix for revenue; alternatives: `count`, `equal`, `blend`). Budget lines without usable history
are allocated pro rata to current-period counterparties; anything left is an `<UNALLOCATED>` leaf. Allocated
budgets sum to the budget exactly.

**Variance identities.** For every leaf (budget line × counterparty) the variance `V = A − B` splits exactly into
two components:

- spending: `rate = (ā − b̄) · n_A` and `volume = V − rate = (n_A − n_B) · b̄`, where `ā, b̄` are the average actual
  and budgeted payment and `n_A, n_B` the numbers of payments;
- revenue: `price = (AP − BP) · AQ` and `volume = (AQ − BQ) · BP`; at product level the volume variance splits
  further into sales-mix `(AQ − AQ_tot · BQ/BQ_tot) · BP` and sales-quantity components.

The components sum to the variance leaf by leaf, so every aggregate shown to the LLM closes exactly.

**Control tests** flag current-period postings:

| test | ledger | rule |
|---|---|---|
| `DUPLICATE` | expense | same vendor, invoice number, amount and invoice date on a different document; graded fallback without invoice date: informative invoice number, postings within 60 days |
| `MISPOST` | expense | vendor new to the unit while ≥ 70 % of its spending in the period is booked to another unit and ≤ 10 % to this one (needs an affinity index across units) |
| `ONE_OFF` | expense | amount ≥ max(2 % of the scope budget, the upper outer fence Q3 + 3·IQR of all amounts) and, for vendors with at least three postings, ≥ 5 × the vendor's median |
| `DUPLICATE` | revenue | repeated invoice line (invoice, product, quantity, price) |
| `ONE_OFF` | revenue | amount ≥ max(2 % of the plan, 10 × the product's median prior-period line) and quantity ≥ 10 × its median prior-period quantity |

Custom tests plug in with [`register_control`](extending.md).

## 2. TAVS (typed additive variance search)

Candidates are every value of both dimensions (for revenue, paired with the price and the volume component), plus
*rule-induced* candidates: the postings flagged by one control test for one counterparty. A greedy search selects
up to `K` drivers; at each step it takes the candidate with the largest absolute residual (a rule-induced candidate
counts its flagged amount only up to the overrun of the budget lines it touches) and removes the explained mass
from the residuals. Selection stops when the best candidate explains less than `eps` of the total absolute
variance.

**Specificity refinement.** When a single cell (budget line × counterparty) carries at least `θ` (0.5) of a
selected element's residual, the driver is reported at that cell.

**Typing.** A driver takes the type of a control test when the flagged postings explain at least half of it;
otherwise it is `UNDERSPEND`/`LOST` (budgeted, no actual), `NEW` (actual, no budget), `RATE`/`PRICE` (rate or price
component dominates) or `VOLUME`. Further tests that explain at least a quarter of a driver are reported as
additional control findings.

## 3. ESR (evidence-sufficient retrieval)

The evidence budget `k` is split over drivers in proportion to `|g|` with the largest-remainder method (at least one
posting per driver while `k` allows). Each candidate posting gets a non-negative **variance responsibility**:

- increases are evidenced by current-period postings: for a rate driver the excess over the budgeted average
  payment, otherwise the amount; for a price driver `(p − BP) · q`; flagged postings come first;
- decreases are evidenced by *counterfactual* prior-period postings that did not recur (postings of counterparties
  that are still active weigh half).

For every driver ESR takes the shortest descending prefix whose responsibility reaches `ρ · |g|` (ρ = 0.8) or fills
the quota. Because responsibilities are non-negative, this prefix is the smallest priority-respecting set that
reaches the target (Proposition 1 of the paper).

## 4. Evidence card

The LLM sees only the card:

```text
[E0] Totals: budget $587,300, actual $699,487, variance $112,187 (19.1% of budget, unfavorable)
Variance drivers:
[E1] account Maintenance, vendor Keystone Paving: variance contribution $114,001 (unfavorable; 101.6% of total
     variance); budget ..., actual ...; rate component ..., volume component ...; driver type: one-off ...
Supporting ledger transactions:
[T1] 2024-08-14 | Keystone Paving | account Maintenance | doc D100541 | ... | $118,500 (current period) (supports E1)
```

and is asked to cite the items it uses, e.g. `[E1][T1]`.

## 5. Accounting-semantic verification

Every sentence is parsed into claims **c = (entity, field, value, direction, support)**:

- *fields* come from an accounting lexicon (budget, actual, variance, rate/price component, volume component, share,
  posting amount, quantity, unit price) with head-noun rules and precedence for component words;
- *entities* are resolved from the text around each number (the entity named after the number, the entity before a
  scope cue, the entity carried over from the previous sentence, or the cited drivers);
- digits inside identifiers and entity names are masked so that they are not read as claims.

Each claim is checked against the values of the cited items. The verifier repairs what the evidence determines
(a wrong citation, a value attached to the wrong field or entity, a rounding beyond tolerance, a wrong direction word
in an entity's segment) and removes sentences whose claims cannot be supported. It then completes the text: the
totals sentence is added if missing, and uncited material drivers are added.

A **final strict re-verification** checks the returned text once more without repairs and removes any sentence
that still violates a constraint. The returned explanation therefore contains only claims supported by the card
(Proposition 2 of the paper).

## 6. Questions

`VERA.ask()` answers follow-up questions from the same card. The question is mapped to one of five intents
(*overall, contributors, duplicates, offsets, priority*) by the LLM (or a keyword router without an LLM), and the
matching analysis facet is rendered deterministically (`mode="intent"`). With `mode="free"` the LLM answers from a
facet-annotated card and the answer is verified like an explanation.
