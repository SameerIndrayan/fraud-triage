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


def cost_curve(y, score, amount, fee: float) -> dict[str, np.ndarray]:
    """cost at every distinct score used as cut-off, plus flag nothing (threshold inf) first"""
    y, score, amount = _arrays(y, score, amount)
    order = np.argsort(-score, kind="stable")  # highest score first
    s = score[order]
    fraud_amt = np.where(y[order], amount[order], 0.0)
    cum_caught = np.cumsum(fraud_amt)
    last_of_group = np.r_[s[1:] != s[:-1], True]  # last row of each run of equal scores
    idx = np.flatnonzero(last_of_group)
    total_fraud = float(fraud_amt.sum())
    thresholds = np.r_[np.inf, s[idx]]
    alerts = np.r_[0, idx + 1]  # flagging at s means every row up to the end of its tie group
    caught = np.r_[0.0, cum_caught[idx]]
    missed = total_fraud - caught
    return {
        "threshold": thresholds,
        "alerts": alerts,
        "missed_amount": missed,
        "review_cost": fee * alerts,
        "total": missed + fee * alerts,
    }


def best_threshold(y, score, amount, fee: float) -> CostBreakdown:
    """cheapest cut-off; on a tie keep the higher threshold so the team reviews fewer alerts"""
    curve = cost_curve(y, score, amount, fee)
    totals = np.round(curve["total"], 6)  # stop float noise from breaking exact ties
    i = int(np.argmin(totals))  # argmin takes the first minimum and the curve runs from high to low threshold
    return cost_at(y, score, amount, float(curve["threshold"][i]), fee)
