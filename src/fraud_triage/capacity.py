"""fixed daily alert budget: review the top n rows of each day by model score or by amount"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from fraud_triage.cost import labels  # one place decides what counts as a fraud label

SECONDS_PER_DAY = 86400
RULES = ("model", "amount")  # model = highest score first, amount = largest transaction first


@dataclass(frozen=True)
class CapacityResult:
    rule: str
    per_day: int
    alerts: int
    alerts_by_day: dict[int, int]
    caught_frauds: int
    total_frauds: int
    caught_amount: float
    total_fraud_amount: float

    @property
    def share_amount_caught(self) -> float:
        return self.caught_amount / self.total_fraud_amount if self.total_fraud_amount else 0.0  # 0 when no fraud

    def to_dict(self) -> dict:
        out = asdict(self)
        out["alerts_by_day"] = {str(k): v for k, v in self.alerts_by_day.items()}  # json keys are strings
        out["share_amount_caught"] = self.share_amount_caught
        return out


def day_of(time) -> np.ndarray:
    t = np.asarray(time, dtype=float)
    if np.any(t < 0) or np.any(~np.isfinite(t)):
        raise ValueError("Time must be finite seconds since the first row")
    return np.floor(t / SECONDS_PER_DAY).astype(int)  # 0 to 86399 is day 0, 86400 starts day 1


def top_n_per_day(time, key, n: int) -> np.ndarray:
    """boolean mask of the n rows with the highest key in each day, ties go to the earlier Time then earlier row"""
    if int(n) != n or n < 0:
        raise ValueError("n must be a whole number of alerts per day, 0 or more")
    key = np.asarray(key, dtype=float)
    time = np.asarray(time, dtype=float)
    if len(key) != len(time):
        raise ValueError("time and key must have the same length")
    if np.isnan(key).any():
        raise ValueError("key has nan, the ranking would be undefined")
    day = day_of(time)
    pos = np.arange(len(key))
    order = np.lexsort((pos, time, -key, day))  # last key sorts first: day, then key high to low, then time, then row
    d = day[order]
    first = np.r_[True, d[1:] != d[:-1]]  # first row of each day in sorted order
    start = np.maximum.accumulate(np.where(first, np.arange(len(d)), 0))  # index where this row's day begins
    rank = np.arange(len(d)) - start  # 0 for the best row of the day
    mask = np.zeros(len(key), dtype=bool)
    mask[order[rank < n]] = True
    return mask


def _frame(df: pd.DataFrame, score_col: str):
    for c in ("Time", "Amount", "Class", score_col):
        if c not in df.columns:
            raise KeyError(f"missing column {c}")
    return (df["Time"].to_numpy(dtype=float), df[score_col].to_numpy(dtype=float),
            df["Amount"].to_numpy(dtype=float), labels(df["Class"].to_numpy()))


def budget(df: pd.DataFrame, n: int, rule: str = "model", score_col: str = "score") -> CapacityResult:
    """frauds and fraud amount caught when n rows a day are reviewed under one rule"""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    time, score, amount, y = _frame(df, score_col)
    key = score if rule == "model" else amount
    flagged = top_n_per_day(time, key, n)
    day = day_of(time)
    days, counts = np.unique(day[flagged], return_counts=True)
    by_day = {int(d): 0 for d in np.unique(day)}  # days with zero alerts still show up
    by_day.update({int(d): int(c) for d, c in zip(days, counts)})
    caught = flagged & y
    return CapacityResult(
        rule=rule,
        per_day=int(n),
        alerts=int(flagged.sum()),
        alerts_by_day=by_day,
        caught_frauds=int(caught.sum()),
        total_frauds=int(y.sum()),
        caught_amount=float(amount[caught].sum()),  # a reviewed fraud counts as stopped in full
        total_fraud_amount=float(amount[y].sum()),
    )


def compare(df: pd.DataFrame, n: int, score_col: str = "score") -> dict[str, CapacityResult]:
    """model ranking against the largest amount rule at the same n alerts per day"""
    return {rule: budget(df, n, rule, score_col) for rule in RULES}


def compare_table(df: pd.DataFrame, budgets=(50, 100, 200), score_col: str = "score") -> pd.DataFrame:
    rows = []
    for n in budgets:
        for rule, r in compare(df, n, score_col).items():
            rows.append({"per_day": n, "rule": rule, "alerts": r.alerts, "caught_frauds": r.caught_frauds,
                         "total_frauds": r.total_frauds, "caught_amount": r.caught_amount,
                         "share_amount_caught": r.share_amount_caught})
    return pd.DataFrame(rows)


def budget_report(df: pd.DataFrame, scores: dict, budgets=(50, 100, 200)) -> dict:
    """json ready comparison for one test part: the amount rule once per budget, then each model's ranking"""
    time = df["Time"].to_numpy(dtype=float)
    days, counts = np.unique(day_of(time), return_counts=True)
    y = labels(df["Class"].to_numpy())
    amount = df["Amount"].to_numpy(dtype=float)
    rows = []
    for n in budgets:
        amt = budget(df, n, "amount", "Amount").to_dict()  # no score needed, same for every model so stored once
        rows.append({"per_day": int(n), "rule": "amount", **{k: amt[k] for k in _KEEP}})
        for name, s in scores.items():
            r = budget(df.assign(_score=np.asarray(s, dtype=float)), n, "model", "_score").to_dict()
            rows.append({"per_day": int(n), "rule": name, **{k: r[k] for k in _KEEP}})
    return {
        "budgets": [int(n) for n in budgets],
        "rows_by_day": {str(int(d)): int(c) for d, c in zip(days, counts)},  # shows how much of each day the part covers
        "hours": [float(time.min() / 3600), float(time.max() / 3600)],
        "total_frauds": int(y.sum()),
        "total_fraud_amount": float(amount[y].sum()),
        "results": rows,
    }


_KEEP = ("alerts", "caught_frauds", "caught_amount", "share_amount_caught")  # per row fields worth saving
