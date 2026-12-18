"""thin end to end run: split, train every model in the registry, pick thresholds on validation, check them on test"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_triage import cost, data, evaluate, models
from fraud_triage.split import rolling_windows, time_split

REPORTS = data.REPO_ROOT / "reports"
FEES = (2.0, 5.0, 20.0)
XGB_FULL = REPORTS / "xgboost_full.json"  # the seed 0 full data fit behind the readme numbers, committed


def _breakdown(c: cost.CostBreakdown) -> dict:
    out = asdict(c)
    out["total"] = c.total
    out["precision"] = c.precision  # none when nothing is flagged
    out["recall"] = c.recall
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


def _thr_json(t: float):
    return float(t) if np.isfinite(t) else None  # none means flag nothing


def threshold_study(y_val, s_val, amt_val, y_test, s_test, amt_test, fee: float, n: int = 1000, seed: int = 0) -> dict:
    """spread of the cheapest validation threshold over resamples, and the single and smoothed choices on test"""
    test = (y_test, s_test, amt_test)
    spread = cost.threshold_bootstrap(y_val, s_val, amt_val, fee, n, seed, test=test)
    q = spread.quantiles()
    choosers = {}
    for name, c in (("single", cost.best_threshold(y_val, s_val, amt_val, fee)),
                    ("smoothed", cost.smoothed_best_threshold(y_val, s_val, amt_val, fee, n, seed))):
        choosers[name] = {
            "threshold": _thr_json(c.threshold),
            "val_alerts": c.alerts,
            "test": _breakdown(cost.cost_at(*test, c.threshold, fee)),  # frozen choice applied to test
        }
    return {
        "fee": fee,
        "resamples": n,
        "val_threshold_q": [_thr_json(t) for t in q["threshold"]],  # 2.5, 50 and 97.5 percent of resample choices
        "val_alerts_q": [int(a) for a in q["val_alerts"]],
        "test_cost_q": q["test_cost"],  # test cost of those resample choices
        "single": choosers["single"],
        "smoothed": choosers["smoothed"],
        "test_cost_at_default_05": cost.cost_at(*test, 0.5, fee).total,
    }


def window_study(df: pd.DataFrame, n_windows: int = 3, fees=FEES, seed: int = 0, names=tuple(models.BUILDERS)) -> list[dict]:
    """average precision and costs per rolling window, every model refit on each window's train part"""
    out = []
    for k, sp in enumerate(rolling_windows(df, n_windows), start=1):
        y_val, a_val = sp.val["Class"].to_numpy(), sp.val["Amount"].to_numpy()
        y_test, a_test = sp.test["Class"].to_numpy(), sp.test["Amount"].to_numpy()
        rows = []
        for name in names:
            _, val, test = score_split(sp, name, seed)  # fresh fit, nothing carried over from the previous window
            s_val, s_test = val["score"].to_numpy(), test["score"].to_numpy()
            rows.append({
                "model": name,
                "average_precision": evaluate.average_precision(y_test, s_test),
                "costs": [fee_report(y_val, s_val, a_val, y_test, s_test, a_test, f) for f in fees],
            })
        out.append({
            "window": k,
            "split": sp.summary().to_dict(orient="records"),
            "no_skill": evaluate.no_skill(y_test),
            "models": rows,
        })
    return out


def score_split(sp, name: str = "xgboost", seed: int = 0):
    """train one model on the early part of a split, return it with scored validation and test frames"""
    model = models.fit(models.build(name, sp.train["Class"], seed=seed), sp.train)
    val = sp.val.assign(score=models.score(model, sp.val))
    test = sp.test.assign(score=models.score(model, sp.test))
    return model, val, test


def score_parts(df: pd.DataFrame, seed: int = 0, name: str = "xgboost"):
    """split by time and score one model, the app uses this with xgboost"""
    sp = time_split(df)
    model, val, test = score_split(sp, name, seed)
    return sp, model, val, test


def saved_parts(df: pd.DataFrame, path: Path = XGB_FULL):
    """same as score_parts for xgboost but with the committed fit instead of a new one"""
    sp = time_split(df)
    model = models.load_xgboost(path)  # a refit on linux is a different model, xgboost row and column sampling depend on the c++ std lib
    val = sp.val.assign(score=models.score(model, sp.val))
    test = sp.test.assign(score=models.score(model, sp.test))
    return sp, model, val, test


def model_report(name: str, val: pd.DataFrame, test: pd.DataFrame, fees=FEES) -> dict:
    y_val, s_val, a_val = val["Class"].to_numpy(), val["score"].to_numpy(), val["Amount"].to_numpy()
    y_test, s_test, a_test = test["Class"].to_numpy(), test["score"].to_numpy(), test["Amount"].to_numpy()
    return {
        "model": name,
        "test_metrics": evaluate.summary(y_test, s_test),
        "costs": [fee_report(y_val, s_val, a_val, y_test, s_test, a_test, f) for f in fees],
    }


def run(df: pd.DataFrame, fees=FEES, seed: int = 0, names=tuple(models.BUILDERS)) -> tuple[dict, dict, pd.DataFrame]:
    sp = time_split(df)  # split once so every model sees exactly the same rows
    fitted, reports = {}, []
    scored = sp.test[["Time", "Amount", "Class"]].copy()
    for name in names:
        fitted[name], val, test = score_split(sp, name, seed)
        reports.append(model_report(name, val, test, fees))
        scored[f"score_{name}"] = test["score"].to_numpy()  # one score column per model
    results = {
        "rows": len(df),
        "frauds": int(df["Class"].sum()),
        "seed": seed,
        "split": sp.summary().to_dict(orient="records"),
        "models": reports,
    }
    return results, fitted, scored


def save(results: dict, fitted: dict, scored: pd.DataFrame, out: Path = REPORTS, tag: str = "full") -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    joblib.dump(fitted, out / f"models_{tag}.joblib")  # dict name -> fitted model, gitignored, rebuilt on each run
    scored.to_csv(out / f"test_scores_{tag}.csv.gz", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    args = ap.parse_args()
    df = data.load_full() if args.data == "full" else data.load_extract()
    results, fitted, scored = run(df)
    save(results, fitted, scored, tag=args.data)
    from fraud_triage import artifact  # late import, artifact imports this module

    folder = artifact.save(artifact.build(df, args.data, fitted=fitted), REPORTS / f"app_{args.data}")  # what the page loads instead of training
    print(f"saved the page artifact to {folder}")
    for r in results["models"]:
        m = r["test_metrics"]
        print(f"{r['model']}: test average precision {m['average_precision']:.4f} (no skill {m['no_skill']:.4f})")
        for c in r["costs"]:
            t = c["test_at_val_threshold"]
            print(f"  fee {c['fee']:>5.1f}: threshold {c['val_threshold']} -> test cost {t['total']:.2f}"
                  f" vs flag nothing {c['test_flag_nothing']['total']:.2f}")


if __name__ == "__main__":
    main()
