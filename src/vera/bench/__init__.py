"""VarBench: controlled driver injection into real ledgers, ledger perturbations and evaluation metrics.

inject   eleven driver types (expense: rate, volume, duplicate, one-off, misposting, discontinued;
         revenue: price, volume, duplicate invoice, one-off order, lost customer) with gold records
noise    ledger perturbations (budget misestimation, name variants, missing metadata, background noise)
metrics  localisation, evidence and explanation metrics (Hit@k, MRR, VER, FCA, VXR, DIR, TRC, ...)
varbench build benchmark tasks from any scopes and score localisers on them
"""
from .inject import PGH_TYPES, RETAIL_TYPES, inject, materiality_base
from .varbench import LOCALISERS, build_tasks, evaluate_localiser

EXPENSE_TYPES, REVENUE_TYPES = PGH_TYPES, RETAIL_TYPES

__all__ = ["inject", "materiality_base", "build_tasks", "evaluate_localiser", "LOCALISERS", "EXPENSE_TYPES",
           "REVENUE_TYPES", "PGH_TYPES", "RETAIL_TYPES"]
