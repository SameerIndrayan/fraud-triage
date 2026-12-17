"""model builders for logistic regression, random forest and xgboost, all trained on the same time split"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Time is left out on purpose: test rows have later times than any training row so the model would extrapolate
MODEL_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def pos_weight(y) -> float:
    y = np.asarray(y)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("training data has no frauds")
    return (len(y) - n_pos) / n_pos  # legit to fraud ratio, about 474 on the full train part


def make_logistic(y_train=None, seed: int = 0) -> Pipeline:
    return make_pipeline(
        StandardScaler(),  # amount is in dollars and the v columns are not unit scaled, the l2 penalty needs one scale
        LogisticRegression(
            class_weight="balanced",  # each fraud weighted by n / (2 * n_fraud), same idea as scale_pos_weight
            C=1.0,
            max_iter=2000,  # lbfgs needs more than the default 100 steps on the full train part
            random_state=seed,  # lbfgs is deterministic anyway, kept so every builder takes a seed
        ),
    )


def make_random_forest(y_train=None, seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,  # no single row leaves, with fraud weighted about 237x one fraud would make a pure leaf
        max_features="sqrt",
        class_weight="balanced_subsample",  # weights recomputed on each bootstrap sample since fraud counts vary per tree
        n_jobs=-1,
        random_state=seed,
    )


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


# one place that lists the models, pipeline and bench loop over it in this order
BUILDERS = {
    "logistic": make_logistic,
    "random_forest": make_random_forest,
    "xgboost": make_xgboost,
}


def build(name: str, y_train, seed: int = 0):
    if name not in BUILDERS:
        raise ValueError(f"unknown model {name!r}, pick one of {list(BUILDERS)}")
    return BUILDERS[name](y_train, seed=seed)  # every builder takes the train labels and a seed


def fit(model, train: pd.DataFrame, target: str = "Class"):
    model.fit(train[MODEL_FEATURES], train[target])
    return model


def load_xgboost(path) -> XGBClassifier:
    m = XGBClassifier()
    m.load_model(path)  # xgboost json keeps the trees and the base score, no refit needed
    return m


def score(model, df: pd.DataFrame) -> np.ndarray:
    if isinstance(model, RandomForestClassifier) and model.n_jobs not in (None, 1):
        n_jobs = model.n_jobs  # fit stays parallel, each tree has its own seed so that part is repeatable
        model.n_jobs = 1  # parallel predict adds tree probs in thread finish order so scores move by 1 ulp run to run
        try:
            return model.predict_proba(df[MODEL_FEATURES])[:, 1]  # trees summed in a fixed order now
        finally:
            model.n_jobs = n_jobs  # put it back so a saved model looks the same as before
    return model.predict_proba(df[MODEL_FEATURES])[:, 1]  # probability-like fraud score in [0, 1]
