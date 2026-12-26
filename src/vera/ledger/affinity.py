"""Counterparty-unit affinity: where each counterparty is usually booked.

The misposting control test flags a counterparty that is new to a unit (cost centre, department, ...) while its
spending in the same period is concentrated in another unit. It needs postings across *all* units, which a single
:class:`~vera.ledger.scope.Scope` does not hold, so the cross-unit picture is supplied as an ``AffinityIndex``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd


class AffinityIndex:
    """Mapping ``(period, counterparty) -> pd.Series(amount per unit)``."""

    def __init__(self, table: Dict[Tuple[str, str], pd.Series]):
        self._t = table

    @classmethod
    def from_frame(cls, df: pd.DataFrame, period: str, counterparty: str, unit: str, amount: str) -> "AffinityIndex":
        """Build the index from a long posting table (all units). Only positive amounts count."""
        d = df[df[amount] > 0]
        g = d.groupby([period, counterparty, unit])[amount].sum()
        return cls({(p, v): grp.droplevel([0, 1]) for (p, v), grp in g.groupby(level=[0, 1])})

    def get(self, period: str, counterparty: str) -> Optional[pd.Series]:
        return self._t.get((period, counterparty))

    def __contains__(self, key) -> bool:
        return key in self._t

    def __len__(self) -> int:
        return len(self._t)

    def __repr__(self) -> str:
        return f"AffinityIndex({len(self._t)} (period, counterparty) pairs)"
