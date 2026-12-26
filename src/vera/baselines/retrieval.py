"""Retrieval baselines (BM25, top-amount, RCA top-amount, driver-conditioned rankers and PIPE-RAG-Ledger).

They share candidate sets and helpers with ESR and therefore live in :mod:`vera.evidence.retrieval`; this module
re-exports them under the baselines namespace.
"""
from ..evidence.retrieval import (Dense, bm25_retrieve, conditioned, pipe_rank, rca_topamount,  # noqa: F401
                                  topamount_retrieve)
