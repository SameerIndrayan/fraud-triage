"""time ordered train / validation / test split, no shuffling"""

from __future__ import annotations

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
