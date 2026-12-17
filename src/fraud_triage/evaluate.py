"""precision-recall measures for a rare positive class"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def average_precision(y, score) -> float:
    return float(average_precision_score(y, score))  # area under the pr curve, step version


def no_skill(y) -> float:
    return float(np.mean(y))  # a random scorer has precision equal to the fraud rate at every recall


def _pr_points(y, score):
    p, r, _ = precision_recall_curve(y, score)
    return p[:-1], r[:-1]  # sklearn adds a fake (precision 1, recall 0) end point, drop it


def recall_at_precision(y, score, min_precision: float) -> float:
    p, r = _pr_points(y, score)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0  # best recall among cut-offs that are precise enough


def precision_at_recall(y, score, min_recall: float) -> float:
    p, r = _pr_points(y, score)
    ok = r >= min_recall
    return float(p[ok].max()) if ok.any() else 0.0


def bootstrap_values(y, score, metric, n: int = 1000, seed: int = 0) -> np.ndarray:
    """metric on n stratified resamples of the rows, frauds and legit rows drawn separately"""
    y, score = np.asarray(y), np.asarray(score)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) == 0:
        raise ValueError("no frauds to resample")
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),  # same fraud count in every resample so the metric is defined
            rng.choice(neg, size=len(neg), replace=True),  # legit rows drawn the same way within their own class
        ])
        out[i] = metric(y[idx], score[idx])
    return out


def bootstrap_ci(y, score, metric, n: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """percentile interval, for level 0.95 the 2.5 and 97.5 percentiles of the resampled metric"""
    vals = bootstrap_values(y, score, metric, n, seed)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(vals, [tail, 100 - tail])  # numpy default linear interpolation between sorted values
    return float(lo), float(hi)


def recall_at_p90(y, score) -> float:
    return recall_at_precision(y, score, 0.90)  # two argument form so bootstrap_ci can call it


INTERVAL_METRICS = {"average_precision": average_precision, "recall_at_p90": recall_at_p90}


def intervals(y, score, n: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    return {k: list(bootstrap_ci(y, score, f, n, seed)) for k, f in INTERVAL_METRICS.items()}


def summary(y, score) -> dict[str, float]:
    return {
        "average_precision": average_precision(y, score),
        "no_skill": no_skill(y),
        "recall_at_p90": recall_at_precision(y, score, 0.90),
        "precision_at_r80": precision_at_recall(y, score, 0.80),
    }
