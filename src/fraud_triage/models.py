"""model builders, all trained on the same time split"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

# Time is left out on purpose: test rows have later times than any training row so the model would extrapolate
MODEL_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def pos_weight(y) -> float:
    y = np.asarray(y)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("training data has no frauds")
    return (len(y) - n_pos) / n_pos  # legit to fraud ratio, about 470 on the full train part


def make_xgboost(y_train, seed: int = 0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight(y_train),  # up-weights each fraud so both classes count the same in the loss
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )


def fit(model, train: pd.DataFrame, target: str = "Class"):
    model.fit(train[MODEL_FEATURES], train[target])
    return model


def score(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[MODEL_FEATURES])[:, 1]  # probability-like fraud score in [0, 1]
