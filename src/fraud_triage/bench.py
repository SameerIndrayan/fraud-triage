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


def run(source: str = "full", seed: int = 0, names=tuple(models.BUILDERS)) -> dict:
    df, t_load = _timed(data.load_full if source == "full" else data.load_extract)
    sp = time_split(df)  # one split shared by every model
    y_val, a_val = sp.val["Class"].to_numpy(), sp.val["Amount"].to_numpy()
    y_test, a_test = sp.test["Class"].to_numpy(), sp.test["Amount"].to_numpy()
    results = []
    for name in names:
        model, t_fit = _timed(models.fit, models.build(name, sp.train["Class"], seed=seed), sp.train)
        s_val = models.score(model, sp.val)
        s_test, t_score = _timed(models.score, model, sp.test)
        results.append({
            "model": name,
            "test_metrics": evaluate.summary(y_test, s_test),
            "costs": [fee_report(y_val, s_val, a_val, y_test, s_test, a_test, f) for f in FEES],
            "timing_seconds": {"fit": round(t_fit, 3), "score_test": round(t_score, 4)},
            "score_rows_per_second": round(len(sp.test) / t_score),
        })
    _, t_curve = _timed(cost.cost_curve, y_test, s_test, a_test, 5.0)  # curve cost does not depend on the model
    return {
        "source": source,
        "rows": len(df),
        "seed": seed,
        "split": sp.summary().to_dict(orient="records"),
        "models": results,
        "timing_seconds": {"load": round(t_load, 3), "cost_curve_test": round(t_curve, 4)},
        "machine": f"{platform.system()} {platform.machine()}, python {platform.python_version()}",
    }


def _thr(t):
    return "flag nothing" if t is None else f"{t:.4f}"


def to_markdown(b: dict) -> str:
    test = b["split"][2]
    train = b["split"][0]
    lines = [
        f"data: {b['source']} ({b['rows']} rows), test part: {test['rows']} rows, {test['frauds']} frauds, seed {b['seed']}",
        "",
        "| model | average precision (PR-AUC) | no-skill | recall at 90% precision | precision at 80% recall "
        "| fit seconds | score test seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in b["models"]:  # one metrics row per model
        m, ts = r["test_metrics"], r["timing_seconds"]
        lines.append(
            f"| {r['model']} | {m['average_precision']:.4f} | {m['no_skill']:.4f} | {m['recall_at_p90']:.4f} "
            f"| {m['precision_at_r80']:.4f} | {ts['fit']} | {ts['score_test']} |"
        )
    lines += [
        "",
        "| model | review fee | threshold (chosen on val) | test alerts | frauds caught | test cost at chosen "
        "| cost at 0.5 | cost flagging nothing | hindsight best on test (threshold) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in b["models"]:
        for c in r["costs"]:
            t, d, n, h = (c["test_at_val_threshold"], c["test_at_default_05"], c["test_flag_nothing"],
                          c["test_hindsight_best"])
            lines.append(
                f"| {r['model']} | {c['fee']:.0f} | {_thr(c['val_threshold'])} | {t['alerts']} "
                f"| {t['caught_frauds']}/{test['frauds']} | {t['total']:.2f} | {d['total']:.2f} | {n['total']:.2f} "
                f"| {h['total']:.2f} ({_thr(h['threshold'])}) |"
            )
    ts = b["timing_seconds"]
    lines += [
        "",
        f"timings on {b['machine']}: load {ts['load']}s, cost curve {ts['cost_curve_test']}s, "
        f"fit on {train['rows']} train rows and score on {test['rows']} test rows per model in the first table",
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
