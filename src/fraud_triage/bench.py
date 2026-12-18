"""benchmark: accuracy and money numbers on the held-out test part, plus timings; the tables live in tables.py"""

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
from fraud_triage.tables import readme_results, to_markdown

README = data.REPO_ROOT / "README.md"
START, END = "<!-- bench results start -->", "<!-- bench results end -->"  # readme block that readme_results owns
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
