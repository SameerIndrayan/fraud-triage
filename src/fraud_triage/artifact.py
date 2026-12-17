"""saved app artifact: the xgboost model, scored validation and test frames and a data checksum, so the page skips training"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_triage import data, models, pipeline
from fraud_triage.split import time_split

FORMAT = 1  # bump when the saved layout changes so older folders get rebuilt instead of misread
META, XGB, VAL, TEST, SCORES = "meta.json", "xgboost.json", "val.parquet", "test.parquet", "test_scores.parquet"


def data_checksum(df: pd.DataFrame) -> str:
    """sha256 over the column names, dtypes and raw values of the columns the models and split use"""
    h = hashlib.sha256()
    h.update(f"rows={len(df)}\n".encode())  # row count up front, a cut file hashes apart even before the values
    for col in data.FEATURES + [data.TARGET]:
        values = np.ascontiguousarray(df[col].to_numpy())  # row order counts, the time split depends on it
        h.update(f"{col}:{values.dtype.str}\n".encode())  # dtype in so float64 1.0 and int8 1 hash apart
        h.update(values.tobytes())
    return h.hexdigest()


def file_checksum(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class AppParts:
    source: str  # full or extract
    xgb: object  # the xgboost model, the cost view and shap use it
    val: pd.DataFrame  # validation part with an xgboost score column
    test: pd.DataFrame  # test part with an xgboost score column
    test_scores: dict  # model name -> test scores, for the pr curves of all three
    key: dict  # what the parts were built from, compared on load


def expected_key(df: pd.DataFrame, source: str, seed: int = 0, xgb_path: Path = pipeline.XGB_FULL) -> dict:
    committed = source == "full" and Path(xgb_path).exists()  # same rule the page always used for the committed fit
    return {
        "format": FORMAT,
        "data_sha256": data_checksum(df),
        "source": source,
        "seed": seed,
        "models": list(models.BUILDERS),
        "xgboost_fit": file_checksum(xgb_path) if committed else "refit",  # a new committed fit also makes the old scores stale
    }


def build(df: pd.DataFrame, source: str, seed: int = 0, fitted: dict | None = None,
          xgb_path: Path = pipeline.XGB_FULL) -> AppParts:
    """train (or reuse fitted) models and score the parts, this is the slow path the artifact saves"""
    key = expected_key(df, source, seed, xgb_path)
    sp = time_split(df)  # one split so all three models are scored on the same test rows
    test_scores = {}
    for name in models.BUILDERS:
        if name == "xgboost" and key["xgboost_fit"] != "refit":
            model = models.load_xgboost(xgb_path)  # the committed fit, so the page matches the readme on any os
        elif fitted and name in fitted:
            model = fitted[name]  # pipeline already trained it on the same split and seed
        else:
            model = models.fit(models.build(name, sp.train["Class"], seed=seed), sp.train)
        s_test = models.score(model, sp.test)
        test_scores[name] = s_test
        if name == "xgboost":
            xgb = model
            val = sp.val.assign(score=models.score(model, sp.val))
            test = sp.test.assign(score=s_test)
    return AppParts(source, xgb, val, test, test_scores, key)


def save(parts: AppParts, folder: Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / META).unlink(missing_ok=True)  # a run cut short leaves no meta, so it reads as missing not as half new
    parts.xgb.save_model(folder / XGB)  # xgboost json holds the trees, portable across machines unlike a pickle
    parts.val.to_parquet(folder / VAL)  # parquet keeps float64 bit for bit and keeps the index (row ids in the full data)
    parts.test.to_parquet(folder / TEST)
    pd.DataFrame(parts.test_scores, index=parts.test.index).to_parquet(folder / SCORES)
    (folder / META).write_text(json.dumps(parts.key, indent=2))  # written last on purpose
    return folder


def load(folder: Path) -> AppParts:
    folder = Path(folder)
    key = json.loads((folder / META).read_text())
    scores = pd.read_parquet(folder / SCORES)
    return AppParts(
        source=key["source"],
        xgb=models.load_xgboost(folder / XGB),
        val=pd.read_parquet(folder / VAL),
        test=pd.read_parquet(folder / TEST),
        test_scores={c: scores[c].to_numpy() for c in scores.columns},
        key=key,
    )


def stale_reason(saved: dict, want: dict) -> str | None:
    """first field where the saved key and the wanted key differ, none when they match"""
    for field in ("format", "data_sha256", "source", "seed", "models", "xgboost_fit"):
        if saved.get(field) != want[field]:
            return f"{field} differs"
    return None


def load_or_build(df: pd.DataFrame, source: str, folder: Path, seed: int = 0,
                  xgb_path: Path = pipeline.XGB_FULL) -> tuple[AppParts, str]:
    """load the saved parts if their key matches this data, else train; the status says which and why"""
    folder = Path(folder)
    want = expected_key(df, source, seed, xgb_path)
    if not (folder / META).exists():
        why = "no saved artifact"
    else:
        saved = json.loads((folder / META).read_text())
        why = stale_reason(saved, want)
        if why is None:
            return load(folder), f"loaded {folder.name}"
    return build(df, source, seed, xgb_path=xgb_path), f"trained ({why})"

