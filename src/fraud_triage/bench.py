"""benchmark: accuracy and money numbers on the held-out test part, plus timings"""

from __future__ import annotations

import argparse
import json
import platform
import time

from fraud_triage import cost, data, evaluate, models
from fraud_triage.pipeline import FEES, REPORTS, fee_report
from fraud_triage.split import time_split


def _timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def run(source: str = "full", seed: int = 0) -> dict:
    df, t_load = _timed(data.load_full if source == "full" else data.load_extract)
    sp = time_split(df)
    model, t_fit = _timed(models.fit, models.make_xgboost(sp.train["Class"], seed=seed), sp.train)
    s_val = models.score(model, sp.val)
    s_test, t_score = _timed(models.score, model, sp.test)
    y_val, a_val = sp.val["Class"].to_numpy(), sp.val["Amount"].to_numpy()
    y_test, a_test = sp.test["Class"].to_numpy(), sp.test["Amount"].to_numpy()
    _, t_curve = _timed(cost.cost_curve, y_test, s_test, a_test, 5.0)
    costs = [fee_report(y_val, s_val, a_val, y_test, s_test, a_test, f) for f in FEES]
    return {
        "source": source,
        "rows": len(df),
        "split": sp.summary().to_dict(orient="records"),
        "test_metrics": evaluate.summary(y_test, s_test),
        "costs": costs,
        "timing_seconds": {
            "load": round(t_load, 3),
            "fit_xgboost": round(t_fit, 3),
            "score_test": round(t_score, 4),
            "cost_curve_test": round(t_curve, 4),
        },
        "score_rows_per_second": round(len(sp.test) / t_score),
        "machine": f"{platform.system()} {platform.machine()}, python {platform.python_version()}",
    }


def _thr(t):
    return "flag nothing" if t is None else f"{t:.4f}"


def to_markdown(b: dict) -> str:
    m = b["test_metrics"]
    test = b["split"][2]
    lines = [
        f"data: {b['source']} ({b['rows']} rows), test part: {test['rows']} rows, {test['frauds']} frauds",
        "",
        "| measure (xgboost, test part) | value |",
        "|---|---|",
        f"| average precision (PR-AUC) | {m['average_precision']:.4f} |",
        f"| no-skill average precision (fraud rate) | {m['no_skill']:.4f} |",
        f"| recall at 90% precision | {m['recall_at_p90']:.4f} |",
        f"| precision at 80% recall | {m['precision_at_r80']:.4f} |",
        "",
        "| review fee | threshold (chosen on val) | test alerts | frauds caught | test cost at chosen | cost at 0.5 | cost flagging nothing | hindsight best on test (threshold) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in b["costs"]:
        t, d, n, h = (c["test_at_val_threshold"], c["test_at_default_05"], c["test_flag_nothing"],
                      c["test_hindsight_best"])
        lines.append(
            f"| {c['fee']:.0f} | {_thr(c['val_threshold'])} | {t['alerts']} | {t['caught_frauds']}/{test['frauds']} "
            f"| {t['total']:.2f} | {d['total']:.2f} | {n['total']:.2f} | {h['total']:.2f} ({_thr(h['threshold'])}) |"
        )
    ts = b["timing_seconds"]
    lines += [
        "",
        f"timings on {b['machine']}: load {ts['load']}s, fit {ts['fit_xgboost']}s, "
        f"score test {ts['score_test']}s ({b['score_rows_per_second']} rows/s), cost curve {ts['cost_curve_test']}s",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--save", action="store_true", help="write reports/benchmark.json")
    args = ap.parse_args()
    b = run(args.data)
    if args.save:
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "benchmark.json").write_text(json.dumps(b, indent=2, default=float))
    print(to_markdown(b))


if __name__ == "__main__":
    main()
