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


def summary(y, score) -> dict[str, float]:
    return {
        "average_precision": average_precision(y, score),
        "no_skill": no_skill(y),
        "recall_at_p90": recall_at_precision(y, score, 0.90),
        "precision_at_r80": precision_at_recall(y, score, 0.80),
    }
