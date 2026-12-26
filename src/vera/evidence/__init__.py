"""Evidence retrieval (ESR) and evidence cards.

retrieval  ESR: evidence-sufficient retrieval by component-aware variance responsibility, plus the driver-conditioned
           and question-based rankers used as baselines
card       evidence-card rendering ([E0] totals, [Ej] drivers, [Ti] postings)
"""
from .card import TYPE_LABEL, driver_block, header, money, pct, totals, txn_block
from .retrieval import esr, quotas, responsibility

__all__ = ["esr", "quotas", "responsibility", "TYPE_LABEL", "driver_block", "header", "money", "pct", "totals",
           "txn_block"]
