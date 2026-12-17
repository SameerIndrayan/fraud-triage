"""thin end to end run: split, train xgboost, pick thresholds on validation, check them on test"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_triage import cost, data, evaluate, models
from fraud_triage.split import time_split

REPORTS = data.REPO_ROOT / "reports"
FEES = (2.0, 5.0, 20.0)


def _breakdown(c: cost.CostBreakdown) -> dict:
    out = asdict(c)
    out["total"] = c.total
    if np.isinf(out["threshold"]):
        out["threshold"] = None  # json has no infinity, None means flag nothing
    return out


def fee_report(y_val, s_val, amt_val, y_test, s_test, amt_test, fee: float) -> dict:
    chosen = cost.best_threshold(y_val, s_val, amt_val, fee)  # picked on validation only
    hindsight = cost.best_threshold(y_test, s_test, amt_test, fee)  # what test would have picked, for the gap
    return {
        "fee": fee,
        "val_threshold": chosen.threshold if np.isfinite(chosen.threshold) else None,
        "test_at_val_threshold": _breakdown(cost.cost_at(y_test, s_test, amt_test, chosen.threshold, fee)),
        "test_at_default_05": _breakdown(cost.cost_at(y_test, s_test, amt_test, 0.5, fee)),
        "test_flag_nothing": _breakdown(cost.cost_at(y_test, s_test, amt_test, np.inf, fee)),
        "test_hindsight_best": _breakdown(hindsight),
    }


def score_parts(df: pd.DataFrame, seed: int = 0):
    """train on the early part, return the model and scored validation and test frames"""
    sp = time_split(df)
    model = models.fit(models.make_xgboost(sp.train["Class"], seed=seed), sp.train)
    val = sp.val.assign(score=models.score(model, sp.val))
    test = sp.test.assign(score=models.score(model, sp.test))
    return sp, model, val, test


def run(df: pd.DataFrame, fees=FEES, seed: int = 0) -> tuple[dict, object, pd.DataFrame]:
    sp, model, val, test = score_parts(df, seed)
    s_val, s_test = val["score"].to_numpy(), test["score"].to_numpy()
    y_val, y_test = val["Class"].to_numpy(), test["Class"].to_numpy()
    a_val, a_test = val["Amount"].to_numpy(), test["Amount"].to_numpy()
    results = {
        "rows": len(df),
        "frauds": int(df["Class"].sum()),
        "split": sp.summary().to_dict(orient="records"),
        "model": "xgboost",
        "test_metrics": evaluate.summary(y_test, s_test),
        "costs": [fee_report(y_val, s_val, a_val, y_test, s_test, a_test, f) for f in fees],
    }
    scored = test[["Time", "Amount", "Class", "score"]]
    return results, model, scored


def save(results: dict, model, scored: pd.DataFrame, out: Path = REPORTS, tag: str = "full") -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    joblib.dump(model, out / f"model_{tag}.joblib")  # gitignored, rebuilt on each run
    scored.to_csv(out / f"test_scores_{tag}.csv.gz", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    args = ap.parse_args()
    df = data.load_full() if args.data == "full" else data.load_extract()
    results, model, scored = run(df)
    save(results, model, scored, tag=args.data)
    m = results["test_metrics"]
    print(f"test average precision {m['average_precision']:.4f} (no skill {m['no_skill']:.4f})")
    for c in results["costs"]:
        t = c["test_at_val_threshold"]
        print(f"fee {c['fee']:>5.1f}: threshold {c['val_threshold']} -> test cost {t['total']:.2f}"
              f" vs flag nothing {c['test_flag_nothing']['total']:.2f}")


if __name__ == "__main__":
    main()
