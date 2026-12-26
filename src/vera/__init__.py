"""VERA: verifiable, evidence-grounded financial variance analysis with LLMs.

Quick start::

    import vera
    ledger = vera.Ledger(postings, vera.LedgerSchema(kind="expense", date="date", amount="amount",
                                                     budget_line="account", counterparty="vendor",
                                                     unit="department"), budget=budget, budget_schema=...)
    engine = vera.VERA(llm="openai:gpt-4o-mini")          # or llm=None for the LLM-free template
    result = engine.explain(ledger.scope(unit="Parks", period="2024"))
    print(result.to_markdown())
"""
from ._version import __version__
from .api import VERA, Answer, Driver, EvidenceItem, Explanation, VarianceAnalysis
from .attribution.controls import register_control, registered_controls, unregister_control
from .ledger import AffinityIndex, BudgetSchema, Ledger, LedgerSchema, Scope, from_frames
from .llm import LLM, CallableLLM, ScriptedLLM, get_llm

__all__ = ["__version__", "VERA", "Answer", "Driver", "EvidenceItem", "Explanation", "VarianceAnalysis",
           "AffinityIndex", "BudgetSchema", "Ledger", "LedgerSchema", "Scope", "from_frames",
           "register_control", "registered_controls", "unregister_control",
           "LLM", "CallableLLM", "ScriptedLLM", "get_llm"]
