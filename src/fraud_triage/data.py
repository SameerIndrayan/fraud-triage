"""load the ulb credit card fraud data from openml and check it"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OPENML_ID = 1597
# direct parquet file, fetch_openml would drop Time because openml marks it as the row id
PARQUET_URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = REPO_ROOT / "data" / "raw" / "creditcard.parquet"
EXTRACT_PATH = REPO_ROOT / "data" / "extract" / "creditcard_extract.csv.gz"

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"


def download(dest: Path = RAW_PATH, url: str = PARQUET_URL) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")  # write to a temp name so a cut download never looks complete
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df[FEATURES + [TARGET]].copy()
    df[TARGET] = df[TARGET].astype(str).astype(int).astype(np.int8)  # openml stores the label as a category '0'/'1'
    df[FEATURES] = df[FEATURES].astype(np.float64)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def validate(df: pd.DataFrame, rows: int = EXPECTED_ROWS, fraud: int = EXPECTED_FRAUD) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if len(df) != rows:
        raise ValueError(f"expected {rows} rows, got {len(df)}")
    n_fraud = int(df[TARGET].sum())
    if n_fraud != fraud:
        raise ValueError(f"expected {fraud} frauds, got {n_fraud}")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("label must be 0 or 1")
    if df[FEATURES].isna().any().any():
        raise ValueError("features contain missing values")


def load_full(path: Path = RAW_PATH, fetch: bool = True) -> pd.DataFrame:
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"{path} not found, run python scripts/fetch_data.py")
        download(path)
    df = tidy(pd.read_parquet(path))
    validate(df)
    return df


def load_extract(path: Path = EXTRACT_PATH) -> pd.DataFrame:
    return tidy(pd.read_csv(path))


def make_extract(df: pd.DataFrame, legit_frac: float = 0.02, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keep = (df[TARGET] == 1).to_numpy().copy()  # every fraud row stays
    keep |= rng.random(len(df)) < legit_frac  # plus a random slice of the legit rows
    return df.loc[keep].reset_index(drop=True)
