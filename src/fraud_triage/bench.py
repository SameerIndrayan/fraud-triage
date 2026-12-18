"""benchmark: accuracy and money numbers on the held-out test part, plus timings"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

from fraud_triage import capacity, cost, data, evaluate, models
from fraud_triage.pipeline import FEES, REPORTS, fee_report, threshold_study, window_study
from fraud_triage.split import time_split

README = data.REPO_ROOT / "README.md"
START, END = "<!-- bench results start -->", "<!-- bench results end -->"  # readme block that readme_results owns
LABELS = {"logistic": "logistic regression", "random_forest": "random forest", "xgboost": "XGBoost"}
BUDGETS = (50, 100, 200)  # alerts per day for the capacity comparison


def _timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def run(source: str = "full", seed: int = 0, names=tuple(models.BUILDERS), n_boot: int = 1000,
        n_windows: int = 0) -> dict:
    df, t_load = _timed(data.load_full if source == "full" else data.load_extract)
    sp = time_split(df)  # one split shared by every model
    y_val, a_val = sp.val["Class"].to_numpy(), sp.val["Amount"].to_numpy()
    y_test, a_test = sp.test["Class"].to_numpy(), sp.test["Amount"].to_numpy()
    results = []
    test_scores = {}  # kept for the daily budget comparison after the loop
    for name in names:
        model, t_fit = _timed(models.fit, models.build(name, sp.train["Class"], seed=seed), sp.train)
        s_val = models.score(model, sp.val)
        s_test, t_score = _timed(models.score, model, sp.test)
        test_scores[name] = s_test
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
    cap, t_cap = _timed(capacity.budget_report, sp.test, test_scores, BUDGETS)  # top n a day on the test part
    out = {
        "source": source,
        "rows": len(df),
        "seed": seed,
        "bootstrap_resamples": n_boot,
        "split": sp.summary().to_dict(orient="records"),
        "models": results,
        "capacity": cap,
        "timing_seconds": {"load": round(t_load, 3), "cost_curve_test": round(t_curve, 4),
                           "capacity": round(t_cap, 4)},
        "machine": f"{platform.system()} {platform.machine()}, python {platform.python_version()}",
    }
    if n_windows:
        windows, t_win = _timed(window_study, df, n_windows, FEES, seed, names)
        out["windows"] = windows
        out["timing_seconds"]["windows"] = round(t_win, 2)  # fit and score of every model on every window
    return out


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


def _rows_frauds(part: dict) -> str:
    return f"{part['rows']:,} ({part['frauds']})"


def _hours(part: dict) -> str:
    return f"{part['time_from'] / 3600:.1f} to {part['time_to'] / 3600:.1f}"  # Time is seconds since the first row


def window_tables(b: dict, label=lambda m: m) -> list[str]:
    """per window average precision table and cost table, empty when the run had no windows"""
    ws = b.get("windows")
    if not ws:
        return []
    names = [r["model"] for r in ws[0]["models"]]
    lines = [
        "| window | train rows (frauds) | val rows (frauds) | test hours | test rows (frauds) | no-skill | "
        + " | ".join(f"AP {label(n)}" for n in names) + " |",
        "|---" * (6 + len(names)) + "|",
    ]
    for w in ws:
        tr, va, te = w["split"]
        lines.append(
            f"| {w['window']} | {_rows_frauds(tr)} | {_rows_frauds(va)} | {_hours(te)} | {_rows_frauds(te)} "
            f"| {w['no_skill']:.4f} | " + " | ".join(f"{r['average_precision']:.4f}" for r in w["models"]) + " |"
        )
    lines += [
        "",
        "| window | review fee | cost flagging nothing | "
        + " | ".join(f"{label(n)} at val choice | {label(n)} at 0.5" for n in names) + " |",
        "|---" * (3 + 2 * len(names)) + "|",
    ]
    for w in ws:
        for i, fee in enumerate(c["fee"] for c in w["models"][0]["costs"]):  # one row per window and fee
            cs = [r["costs"][i] for r in w["models"]]
            lines.append(
                f"| {w['window']} | {fee:.0f} | {cs[0]['test_flag_nothing']['total']:.2f} | "
                + " | ".join(f"{c['test_at_val_threshold']['total']:.2f} | {c['test_at_default_05']['total']:.2f}"
                             for c in cs) + " |"
            )
    return lines


def capacity_table(b: dict, label=lambda m: m) -> list[str]:
    """share of test fraud dollars caught at each daily budget, amount rule first then each model"""
    c = b.get("capacity")
    if not c:
        return []
    lines = [
        "| alerts per day | rule | alerts | frauds caught | fraud dollars caught | share of fraud dollars |",
        "|---|---|---|---|---|---|",
    ]
    for r in c["results"]:
        rule = "largest amounts" if r["rule"] == "amount" else f"{label(r['rule'])} score"
        lines.append(
            f"| {r['per_day']} | {rule} | {r['alerts']} | {r['caught_frauds']}/{c['total_frauds']} "
            f"| {_money(r['caught_amount'])} | {100 * r['share_amount_caught']:.1f}% |"
        )
    return lines


def _days(c: dict) -> str:
    return ", ".join(f"day {d}: {n:,} rows" for d, n in c["rows_by_day"].items())


def _span(c: dict) -> str:
    if len(c["rows_by_day"]) == 1:
        return f"lies inside one day ({_days(c)}), so each budget is spent once"  # the full data case
    return f"covers {len(c['rows_by_day'])} days ({_days(c)}), so each budget is spent once per day"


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
    if b.get("capacity"):
        c = b["capacity"]
        lines += [
            "",
            f"daily alert budget on the test part (hours {c['hours'][0]:.1f} to {c['hours'][1]:.1f}, {_days(c)}): "
            f"top n a day by score vs the n largest amounts, of {_money(c['total_fraud_amount'])} in fraud",
            "",
            *capacity_table(b),
        ]
    if b.get("windows"):
        lines += [
            "",
            f"rolling windows: {len(b['windows'])} forward windows, each model refit on each window's train part, "
            "threshold chosen on the window's val block and applied to its test block",
            "",
            *window_tables(b),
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
    if b.get("capacity"):
        c = b["capacity"]
        lines += [
            "",
            f"Fixed number of reviews per day: review the top N test transactions of each day by model score, or the "
            f"N largest amounts (docs/HOW_IT_WORKS.md, section 12). The test part runs from hour {c['hours'][0]:.1f} "
            f"to {c['hours'][1]:.1f} and {_span(c)}. "
            f"Share of the {_money(c['total_fraud_amount'])} test fraud dollars caught:",
            "",
            *capacity_table(b, lambda m: LABELS.get(m, m)),
        ]
    if b.get("windows"):
        n = len(b["windows"])
        lines += [
            "",
            f"Rolling windows: the timeline is cut into {n + 2} blocks of about equal row count. Window k trains every "
            "model on blocks 1 to k, picks the threshold on block k + 1 and is tested on block k + 2, so each test "
            f"block is later than everything used to build it. Window {n} is the split in the tables above.",
            "",
            *window_tables(b, lambda m: LABELS.get(m, m)),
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
        f"the threshold study at three fees took {study}."
        + (f" The rolling windows took {b['timing_seconds']['windows']:.1f} s for all models." if b.get("windows") else ""),
    ]
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    i, j = text.index(START), text.index(END)  # value error if the markers are missing
    return text[: i + len(START)] + "\n" + block + "\n" + text[j:]


def readme_block(text: str) -> str:
    return text[text.index(START) + len(START): text.index(END)].strip("\n")


def summary_text(b: dict) -> str:
    head = f"## benchmark, {b['source']} data"  # one heading so several runs in one job stay apart
    return f"{head}\n\n{to_markdown(b)}\n\n"  # blank lines around it or github glues the tables together


def write_summary(b: dict, path: str | os.PathLike) -> Path:
    path = Path(path)
    with path.open("a", encoding="utf-8") as f:  # append, other steps may have written to the same summary
        f.write(summary_text(b))
    return path


def summary_path(arg: str, env=os.environ) -> str | None:
    if arg:  # an explicit path wins
        return arg
    return env.get("GITHUB_STEP_SUMMARY") or None  # github actions sets this for every step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the 95%% intervals")
    ap.add_argument("--windows", type=int, default=0, metavar="N",
                    help="also refit and score every model on N rolling time windows")
    ap.add_argument("--save", action="store_true", help="write reports/benchmark.json")
    ap.add_argument("--readme", action="store_true", help="rewrite the readme results block from this run")
    ap.add_argument("--summary", nargs="?", const="", default=None, metavar="PATH",
                    help="append the tables to PATH, or to $GITHUB_STEP_SUMMARY when no path is given")
    args = ap.parse_args()
    summary = None if args.summary is None else summary_path(args.summary)
    if args.summary is not None and summary is None:
        ap.error("--summary needs a path when GITHUB_STEP_SUMMARY is not set")  # fail before the long run
    if args.readme and args.data != "full":
        ap.error("--readme only makes sense with --data full")  # readme quotes the full data run
    b = run(args.data, n_boot=args.n_boot, n_windows=args.windows)
    if args.save:
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "benchmark.json").write_text(json.dumps(b, indent=2, default=float))
    if args.readme:
        b = json.loads(json.dumps(b, default=float))  # same values the saved file holds
        README.write_text(replace_block(README.read_text(), readme_results(b)))
    if summary:
        write_summary(b, summary)
    print(to_markdown(b))


if __name__ == "__main__":
    main()
