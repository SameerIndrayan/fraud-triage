"""time ordered train / validation / test split, no shuffling, plus rolling forward windows"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    cut_val: float  # first Time value that goes to validation
    cut_test: float  # first Time value that goes to test

    def summary(self, target: str = "Class") -> pd.DataFrame:
        rows = []
        for name, part in (("train", self.train), ("val", self.val), ("test", self.test)):
            n_fraud = int(part[target].sum())
            rows.append({
                "part": name,
                "rows": len(part),
                "frauds": n_fraud,
                "fraud_rate": n_fraud / len(part) if len(part) else float("nan"),
                "time_from": float(part["Time"].min()),
                "time_to": float(part["Time"].max()),
            })
        return pd.DataFrame(rows)


def time_split(df: pd.DataFrame, val_frac: float = 0.2, test_frac: float = 0.2, time_col: str = "Time") -> Split:
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum below 1")
    t = np.sort(df[time_col].to_numpy())
    n = len(t)
    cut_val = t[int(n * (1 - val_frac - test_frac))]  # time at the row where validation should start
    cut_test = t[int(n * (1 - test_frac))]
    if cut_test <= cut_val:
        raise ValueError("not enough distinct time values to make three parts")
    # rows sharing a timestamp all land in the same part, ties go to the later part
    train = df[df[time_col] < cut_val]
    val = df[(df[time_col] >= cut_val) & (df[time_col] < cut_test)]
    test = df[df[time_col] >= cut_test]
    return Split(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True),
                 float(cut_val), float(cut_test))


def window_cuts(times, n_windows: int) -> np.ndarray:
    """n_windows + 1 cut times that chop the timeline into n_windows + 2 blocks of about equal row count"""
    if n_windows < 1:
        raise ValueError("n_windows must be at least 1")
    t = np.sort(np.asarray(times))
    n, n_blocks = len(t), n_windows + 2
    cuts = np.array([t[n * k // n_blocks] for k in range(1, n_blocks)])  # integer maths so the cut row is exact
    if len(np.unique(cuts)) < len(cuts) or cuts[0] <= t[0]:
        raise ValueError("not enough distinct time values for that many windows")  # a block would be empty
    return cuts


def rolling_windows(df: pd.DataFrame, n_windows: int = 3, time_col: str = "Time") -> Iterator[Split]:
    """n_windows splits moving forward one block at a time, with n_windows=3 the last one is time_split"""
    cuts = window_cuts(df[time_col].to_numpy(), n_windows)  # checked here so a bad n fails before the loop
    return _windows(df, cuts, time_col)


def _windows(df: pd.DataFrame, cuts: np.ndarray, time_col: str) -> Iterator[Split]:
    t = df[time_col]
    for k in range(len(cuts) - 1):
        cut_val, cut_test = cuts[k], cuts[k + 1]
        cut_end = cuts[k + 2] if k + 2 < len(cuts) else np.inf  # last window tests up to the end of the data
        train = df[t < cut_val]  # blocks 0..k so train grows, ties go to the later part like time_split
        val = df[(t >= cut_val) & (t < cut_test)]  # block k + 1 picks the threshold
        test = df[(t >= cut_test) & (t < cut_end)]  # block k + 2, later than anything the model or threshold saw
        yield Split(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True),
                    float(cut_val), float(cut_test))
