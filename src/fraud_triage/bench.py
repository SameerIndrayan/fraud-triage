"""benchmark: accuracy and money numbers on the held-out test part, plus timings"""

from __future__ import annotations

import argparse
import json
import platform
import time

from fraud_triage import cost, data, evaluate, models
from fraud_triage.pipeline import FEES, REPORTS, fee_report, threshold_study
from fraud_triage.split import time_split

README = data.REPO_ROOT / "README.md"
START, END = "<!-- bench results start -->", "<!-- bench results end -->"  # readme block that readme_results owns
LABELS = {"logistic": "logistic regression", "random_forest": "random forest", "xgboost": "XGBoost"}


def _timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def run(source: str = "full", seed: int = 0, names=tuple(models.BUILDERS), n_boot: int = 1000) -> dict:
    df, t_load = _timed(data.load_full if source == "full" else data.load_extract)
    sp = time_split(df)  # one split shared by every model
    y_val, a_val = sp.val["Class"].to_numpy(), sp.val["Amount"].to_numpy()
    y_test, a_test = sp.test["Class"].to_numpy(), sp.test["Amount"].to_numpy()
    results = []
    for name in names:
        model, t_fit = _timed(models.fit, models.build(name, sp.train["Class"], seed=seed), sp.train)
        s_val = models.score(model, sp.val)
        s_test, t_score = _timed(models.score, model, sp.test)
        ci, t_boot = _timed(evaluate.intervals, y_test, s_test, n_boot, seed)  # stratified bootstrap of test rows
        t0 = time.perf_counter()
        study = [threshold_study(y_val, s_val, a_val, y_test, s_test, a_test, f, n_boot, seed) for f in FEES]
        t_study = time.perf_counter() - t0  # resamples validation rows, not test rows
        results.append({
            "model": name,
            "test_metrics": evaluate.summary(y_test, s_test),
            "test_intervals_95": ci,
            "costs": [fee_report(y_val, s_val, a_val, y_test, s_test, a_test, f) for f in FEES],
            "threshold_study": study,
            "timing_seconds": {"fit": round(t_fit, 3), "score_test": round(t_score, 4), "bootstrap": round(t_boot, 2),
                               "threshold_study": round(t_study, 2)},
            "score_rows_per_second": round(len(sp.test) / t_score),
        })
    _, t_curve = _timed(cost.cost_curve, y_test, s_test, a_test, 5.0)  # curve cost does not depend on the model
    return {
        "source": source,
        "rows": len(df),
        "seed": seed,
        "bootstrap_resamples": n_boot,
        "split": sp.summary().to_dict(orient="records"),
        "models": results,
        "timing_seconds": {"load": round(t_load, 3), "cost_curve_test": round(t_curve, 4)},
        "machine": f"{platform.system()} {platform.machine()}, python {platform.python_version()}",
    }


def _thr(t):
    return "flag nothing" if t is None else f"{t:.4f}"


def _ci(pair):
    return f"{pair[0]:.3f} to {pair[1]:.3f}"


STUDY_HEADER = [
    "| model | review fee | resample thresholds (2.5% / median / 97.5%) | val alerts at them | test cost at them "
    "| single choice: threshold, test cost | smoothed choice: threshold (val alerts), test cost | cost at 0.5 |",
    "|---|---|---|---|---|---|---|---|",
]


def _study_table(b: dict, label=lambda m: m) -> list[str]:
    lines = list(STUDY_HEADER)
    for r in b["models"]:
        for s in r["threshold_study"]:  # one row per model and fee
            one, sm = s["single"], s["smoothed"]
            lines.append(
                f"| {label(r['model'])} | {s['fee']:.0f} | {' / '.join(_thr(x) for x in s['val_threshold_q'])} "
                f"| {' / '.join(str(a) for a in s['val_alerts_q'])} "
                f"| {' / '.join(f'{c:.2f}' for c in s['test_cost_q'])} "
                f"| {_thr(one['threshold'])}, {one['test']['total']:.2f} "
                f"| {_thr(sm['threshold'])} ({sm['val_alerts']}), {sm['test']['total']:.2f} "
                f"| {s['test_cost_at_default_05']:.2f} |"
            )
    return lines


def to_markdown(b: dict) -> str:
    test = b["split"][2]
    train = b["split"][0]
    lines = [
        f"data: {b['source']} ({b['rows']} rows), test part: {test['rows']} rows, {test['frauds']} frauds, seed {b['seed']}",
        "",
        f"95% intervals from {b['bootstrap_resamples']} stratified bootstrap resamples of the test rows",
        "",
        "| model | average precision (PR-AUC) | AP 95% interval | no-skill | recall at 90% precision "
        "| recall 95% interval | precision at 80% recall | fit seconds | score test seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in b["models"]:  # one metrics row per model
        m, ts, ci = r["test_metrics"], r["timing_seconds"], r["test_intervals_95"]
        lines.append(
            f"| {r['model']} | {m['average_precision']:.4f} | {_ci(ci['average_precision'])} | {m['no_skill']:.4f} "
            f"| {m['recall_at_p90']:.4f} | {_ci(ci['recall_at_p90'])} | {m['precision_at_r80']:.4f} "
            f"| {ts['fit']} | {ts['score_test']} |"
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
    lines += [
        "",
        f"threshold stability: cheapest validation threshold on {b['bootstrap_resamples']} stratified resamples "
        "of the validation rows, and the single-sample and smoothed choices applied to test",
        "",
        *_study_table(b),
    ]
    ts = b["timing_seconds"]
    lines += [
        "",
        f"timings on {b['machine']}: load {ts['load']}s, cost curve {ts['cost_curve_test']}s, "
        f"fit on {train['rows']} train rows and score on {test['rows']} test rows per model in the first table",
    ]
    return "\n".join(lines)


def _money(x: float) -> str:
    return f"{x:,.2f}"


def readme_results(b: dict, cost_model: str = "xgboost") -> str:
    """the readme results tables, built only from a saved benchmark dict so the two cannot drift"""
    test, train = b["split"][2], b["split"][0]
    nothing = b["models"][0]["costs"][0]["test_flag_nothing"]["total"]  # flagging nothing misses every fraud amount
    lines = [
        f"Full data, test part = last 20 percent of the timeline: {test['rows']:,} transactions, "
        f"{test['frauds']} frauds, {_money(nothing)} in fraud amount.",
        "",
        "| model (test part) | average precision (PR-AUC) | 95% interval | no-skill | recall at 90% precision "
        "| 95% interval | precision at 80% recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in b["models"]:
        m, ci = r["test_metrics"], r["test_intervals_95"]
        lines.append(
            f"| {LABELS.get(r['model'], r['model'])} | {m['average_precision']:.4f} | {_ci(ci['average_precision'])} "
            f"| {m['no_skill']:.4f} | {m['recall_at_p90']:.4f} | {_ci(ci['recall_at_p90'])} "
            f"| {m['precision_at_r80']:.4f} |"
        )
    lines += [
        "",
        f"Intervals: 2.5 and 97.5 percentiles over {b['bootstrap_resamples']:,} stratified bootstrap resamples "
        f"of the test rows (seed {b['seed']}).",
        "",
        f"Costs with the {LABELS.get(cost_model, cost_model)} scores (the bench prints the same table for the other models):",
        "",
        "| review fee | threshold (chosen on val) | test alerts | frauds caught | test cost at chosen | cost at 0.5 "
        "| cost flagging nothing | hindsight best on test (threshold) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in next(r for r in b["models"] if r["model"] == cost_model)["costs"]:
        t, d, n, h = (c["test_at_val_threshold"], c["test_at_default_05"], c["test_flag_nothing"],
                      c["test_hindsight_best"])
        lines.append(
            f"| {c['fee']:.0f} | {_thr(c['val_threshold'])} | {t['alerts']} | {t['caught_frauds']}/{test['frauds']} "
            f"| {t['total']:.2f} | {d['total']:.2f} | {n['total']:.2f} | {h['total']:.2f} ({_thr(h['threshold'])}) |"
        )
    lines += [
        "",
        f"How stable is the threshold: each of {b['bootstrap_resamples']:,} stratified resamples of the validation rows "
        "picks its own cheapest threshold, and that threshold is applied to test. The smoothed choice is the alert "
        "count with the lowest mean cost over the same resamples (docs/HOW_IT_WORKS.md, section 10).",
        "",
        *_study_table(b, lambda m: LABELS.get(m, m)),
    ]
    names = [LABELS.get(r["model"], r["model"]) for r in b["models"]]
    fit = ", ".join(f"{n} {r['timing_seconds']['fit']:.2f} s" for n, r in zip(names, b["models"]))
    score = ", ".join(f"{r['timing_seconds']['score_test']} s" for r in b["models"])
    boot = ", ".join(f"{r['timing_seconds']['bootstrap']:.1f} s" for r in b["models"])
    study = ", ".join(f"{r['timing_seconds']['threshold_study']:.1f} s" for r in b["models"])
    lines += [
        "",
        f"Timings from the same run ({b['machine']}), fitting on the {train['rows']:,} training rows: {fit}. "
        f"Scoring the {test['rows']:,} test rows took {score}. "
        f"The {b['bootstrap_resamples']:,} bootstrap resamples took {boot}; "
        f"the threshold study at three fees took {study}.",
    ]
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    i, j = text.index(START), text.index(END)  # value error if the markers are missing
    return text[: i + len(START)] + "\n" + block + "\n" + text[j:]


def readme_block(text: str) -> str:
    return text[text.index(START) + len(START): text.index(END)].strip("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the 95%% intervals")
    ap.add_argument("--save", action="store_true", help="write reports/benchmark.json")
    ap.add_argument("--readme", action="store_true", help="rewrite the readme results block from this run")
    args = ap.parse_args()
    if args.readme and args.data != "full":
        ap.error("--readme only makes sense with --data full")  # readme quotes the full data run
    b = run(args.data, n_boot=args.n_boot)
    if args.save:
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "benchmark.json").write_text(json.dumps(b, indent=2, default=float))
    if args.readme:
        b = json.loads(json.dumps(b, default=float))  # same values the saved file holds
        README.write_text(replace_block(README.read_text(), readme_results(b)))
    print(to_markdown(b))


if __name__ == "__main__":
    main()
