"""money view of an alert threshold: missed fraud amount plus review fees"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostBreakdown:
    threshold: float
    alerts: int
    caught_frauds: int
    missed_frauds: int
    caught_amount: float
    missed_amount: float
    review_cost: float

    @property
    def total(self) -> float:
        return self.missed_amount + self.review_cost


def _arrays(y, score, amount):
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=float)
    amount = np.asarray(amount, dtype=float)
    if not (len(y) == len(score) == len(amount)):
        raise ValueError("y, score and amount must have the same length")
    return y, score, amount


def cost_at(y, score, amount, threshold: float, fee: float) -> CostBreakdown:
    y, score, amount = _arrays(y, score, amount)
    flagged = score >= threshold  # an alert means score at or above the cut-off
    caught = flagged & y
    missed = ~flagged & y  # a missed fraud costs its full amount
    return CostBreakdown(
        threshold=float(threshold),
        alerts=int(flagged.sum()),
        caught_frauds=int(caught.sum()),
        missed_frauds=int(missed.sum()),
        caught_amount=float(amount[caught].sum()),
        missed_amount=float(amount[missed].sum()),
        review_cost=float(fee * flagged.sum()),  # every alert costs one review whether fraud or not
    )
