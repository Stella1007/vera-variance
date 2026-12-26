"""Explanation, verification and question answering.

methods   prompt construction for VERA, its ablations and the LLM baselines; post-processing
claims    accounting-semantic claims c = (entity, field, value, direction, support) and field tables
verify    claim verification, repair and final re-verification
template  LLM-free rendering of the evidence card
qa        analyst intents, question routing, analysis facets and intent-guided answers
"""
from .template import render_template
from .verify import verify_repair

__all__ = ["render_template", "verify_repair"]
