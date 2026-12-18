"""money view of an alert threshold: missed fraud amount plus review fees"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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

    @property
    def precision(self) -> float | None:
        if self.alerts == 0:
            return None  # no alerts means precision is undefined, not 0
        return self.caught_frauds / self.alerts  # share of alerts that were fraud

    @property
    def recall(self) -> float | None:
        frauds = self.caught_frauds + self.missed_frauds
        if frauds == 0:
            return None  # no fraud in the part, nothing to recall
        return self.caught_frauds / frauds  # share of frauds that got an alert


def labels(y) -> np.ndarray:
    """fraud labels as bool, only 0 and 1 allowed in any form (int, float, bool, '0'/'1' strings)"""
    raw = np.asarray(y)
    if raw.dtype == bool:
        return raw
    try:
        num = raw.astype(float)  # '1' becomes 1.0, plain astype(bool) would make the string '0' true
    except ValueError:
        raise ValueError("labels must be 0 or 1") from None  # words like 'yes' end up here
    if not np.isin(num, (0.0, 1.0)).all():  # nan and 2 fail this too
        raise ValueError("labels must be 0 or 1")
    return num == 1.0


def _arrays(y, score, amount):
    y = labels(y)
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


# --- how stable is the cheapest threshold: stratified bootstrap of the validation rows ---


def stratified_indices(y, rng) -> np.ndarray:
    """one resample of the rows, frauds drawn from frauds and legit from legit, same draw as evaluate.bootstrap_values"""
    y = labels(y)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    return np.concatenate([
        rng.choice(pos, size=len(pos), replace=True) if len(pos) else pos,  # fraud count stays fixed
        rng.choice(neg, size=len(neg), replace=True) if len(neg) else neg,
    ])


def _ranked(y, score, amount):
    y, score, amount = _arrays(y, score, amount)
    order = np.argsort(-score, kind="stable")  # same order as cost_curve
    s = score[order]
    fraud_amt = np.where(y[order], amount[order], 0.0)
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])  # last row of each tie group
    group = np.r_[0, np.cumsum(s[1:] != s[:-1])]  # tie group number of every row
    return order, s, fraud_amt, ends, group


def _weighted_total(w, fraud_amt, ends, fee):
    """cost curve when row i counts w[i] times, w in ranked order, first entry is flag nothing"""
    caught = np.cumsum(w * fraud_amt)[ends]
    alerts = np.cumsum(w)[ends]
    total_fraud = float((w * fraud_amt).sum())
    return np.r_[total_fraud, total_fraud - caught + fee * alerts]


def _first_min(totals) -> int:
    return int(np.argmin(np.round(totals, 6)))  # same tie rule as best_threshold, higher threshold wins


@dataclass(frozen=True)
class ThresholdSpread:
    thresholds: np.ndarray  # cheapest threshold on each resample, inf means flag nothing
    val_alerts: np.ndarray  # alerts that threshold raises on the real validation rows
    test_costs: np.ndarray | None  # cost on test of each resample threshold, none if no test given

    def quantiles(self, q=(0.025, 0.5, 0.975)) -> dict[str, list[float]]:
        # inverted cdf picks real values so inf never gets interpolated into nan
        out = {
            "threshold": np.quantile(self.thresholds, q, method="inverted_cdf").tolist(),
            "val_alerts": np.quantile(self.val_alerts, q, method="inverted_cdf").tolist(),
        }
        if self.test_costs is not None:
            out["test_cost"] = np.quantile(self.test_costs, q, method="inverted_cdf").tolist()
        return out


def threshold_bootstrap(y, score, amount, fee: float, n: int = 1000, seed: int = 0,
                        test=None) -> ThresholdSpread:
    """cheapest threshold on n stratified resamples of the validation rows, test = (y, score, amount) or none"""
    y_arr = labels(y)
    order, s, fraud_amt, ends, _ = _ranked(y, score, amount)
    thr = np.r_[np.inf, s[ends]]
    rng = np.random.default_rng(seed)
    thresholds = np.empty(n)
    for b in range(n):
        w = np.bincount(stratified_indices(y_arr, rng), minlength=len(s))[order]  # times each ranked row was drawn
        thresholds[b] = thr[_first_min(_weighted_total(w, fraud_amt, ends, fee))]
    val_alerts = np.array([(s >= t).sum() for t in thresholds])
    test_costs = None
    if test is not None:
        curve = cost_curve(*test, fee)  # cost of every test cut-off, read each resample threshold off it
        idx = np.searchsorted(-curve["threshold"], -thresholds, side="right") - 1  # last test cut-off at or above t
        test_costs = curve["total"][idx]
    return ThresholdSpread(thresholds, val_alerts, test_costs)


def bootstrap_alert_cost(y, score, amount, fee: float, n: int = 1000, seed: int = 0) -> dict[str, np.ndarray]:
    """mean cost over resamples of flagging the top k rows of each resample, for k = 0 .. rows"""
    y_arr = labels(y)
    order, s, fraud_amt, ends, group = _ranked(y, score, amount)
    rows = len(s)
    k = np.arange(1, rows + 1)
    rng = np.random.default_rng(seed)
    acc = np.zeros(rows + 1)
    for _ in range(n):
        w = np.bincount(stratified_indices(y_arr, rng), minlength=rows)[order]
        totals = _weighted_total(w, fraud_amt, ends, fee)
        row_of_k = np.searchsorted(np.cumsum(w), k)  # ranked row holding the k-th alert of this resample
        acc += np.r_[totals[0], totals[1 + group[row_of_k]]]  # k fixed not the score, a fixed score would average back to the plain cost
    return {"alerts": np.r_[0, k], "threshold": np.r_[np.inf, s], "mean_total": acc / n}


def smoothed_best_threshold(y, score, amount, fee: float, n: int = 1000, seed: int = 0) -> CostBreakdown:
    """threshold whose alert count has the lowest mean bootstrap cost, fewer alerts on a tie"""
    curve = bootstrap_alert_cost(y, score, amount, fee, n, seed)
    i = _first_min(curve["mean_total"])  # index 0 is flag nothing then one more alert per step
    return cost_at(y, score, amount, float(curve["threshold"][i]), fee)


def alert_queue(frame: pd.DataFrame, threshold: float, score_col: str = "score") -> pd.DataFrame:
    """rows flagged at a threshold, highest score first, the list an analyst works through"""
    mask = frame[score_col].to_numpy(dtype=float) >= threshold  # same at or above rule as cost_at
    flagged = frame[mask]
    pos = np.flatnonzero(mask)  # position in the part, lets the app find the row again
    out = pd.DataFrame({
        "row": pos,
        "hour": flagged["Time"].to_numpy(dtype=float) / 3600,  # seconds since the first transaction in hours
        "amount": flagged["Amount"].to_numpy(dtype=float),
        "score": flagged[score_col].to_numpy(dtype=float),
        "fraud": labels(flagged["Class"].to_numpy()),  # the true label, known only after the fact
    })
    order = np.lexsort((out["row"].to_numpy(), -out["score"].to_numpy()))  # score high to low, ties go to the earlier row
    return out.iloc[order].reset_index(drop=True)
