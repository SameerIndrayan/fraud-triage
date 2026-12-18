"""markdown tables from a benchmark dict, for the terminal, the ci summary and the readme results block"""

from __future__ import annotations

LABELS = {"logistic": "logistic regression", "random_forest": "random forest", "xgboost": "XGBoost"}

METRIC_HEADER = ("| average precision (PR-AUC) | {ap} | no-skill | recall at 90% precision | {rec} "
                 "| precision at 80% recall |")
COST_HEADER = ("| threshold (chosen on val) | test alerts | frauds caught | test cost at chosen | cost at 0.5 "
               "| cost flagging nothing | hindsight best on test (threshold) |")
STUDY_HEADER = [
    "| model | review fee | resample thresholds (2.5% / median / 97.5%) | val alerts at them | test cost at them "
    "| single choice: threshold, test cost | smoothed choice: threshold (val alerts), test cost | cost at 0.5 |",
    "|---|---|---|---|---|---|---|---|",
]


def _thr(t):
    return "flag nothing" if t is None else f"{t:.4f}"


def _ci(pair):
    return f"{pair[0]:.3f} to {pair[1]:.3f}"


def _money(x: float) -> str:
    return f"{x:,.2f}"


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"  # one markdown table line


def _rule(n: int) -> str:
    return "|---" * n + "|"  # the line under a header with n columns


def readme_label(m: str) -> str:
    return LABELS.get(m, m)  # unknown names pass through as they are


def metric_cells(r: dict) -> list[str]:
    """average precision, its interval, no-skill, recall at 90% precision, its interval, precision at 80% recall"""
    m, ci = r["test_metrics"], r["test_intervals_95"]
    return [f"{m['average_precision']:.4f}", _ci(ci["average_precision"]), f"{m['no_skill']:.4f}",
            f"{m['recall_at_p90']:.4f}", _ci(ci["recall_at_p90"]), f"{m['precision_at_r80']:.4f}"]


def cost_cells(c: dict, frauds: int) -> list[str]:
    """one fee row of the cost table, everything after the model and fee columns"""
    t, d, n, h = c["test_at_val_threshold"], c["test_at_default_05"], c["test_flag_nothing"], c["test_hindsight_best"]
    return [_thr(c["val_threshold"]), t["alerts"], f"{t['caught_frauds']}/{frauds}", f"{t['total']:.2f}",
            f"{d['total']:.2f}", f"{n['total']:.2f}", f"{h['total']:.2f} ({_thr(h['threshold'])})"]


def study_table(b: dict, label=lambda m: m) -> list[str]:
    lines = list(STUDY_HEADER)
    for r in b["models"]:
        for s in r["threshold_study"]:  # one row per model and fee
            one, sm = s["single"], s["smoothed"]
            lines.append(_row([
                label(r["model"]), f"{s['fee']:.0f}", " / ".join(_thr(x) for x in s["val_threshold_q"]),
                " / ".join(str(a) for a in s["val_alerts_q"]),
                " / ".join(f"{c:.2f}" for c in s["test_cost_q"]),
                f"{_thr(one['threshold'])}, {one['test']['total']:.2f}",
                f"{_thr(sm['threshold'])} ({sm['val_alerts']}), {sm['test']['total']:.2f}",
                f"{s['test_cost_at_default_05']:.2f}",
            ]))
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
        _rule(6 + len(names)),
    ]
    for w in ws:
        tr, va, te = w["split"]
        lines.append(_row([w["window"], _rows_frauds(tr), _rows_frauds(va), _hours(te), _rows_frauds(te),
                           f"{w['no_skill']:.4f}", *(f"{r['average_precision']:.4f}" for r in w["models"])]))
    lines += [
        "",
        "| window | review fee | cost flagging nothing | "
        + " | ".join(f"{label(n)} at val choice | {label(n)} at 0.5" for n in names) + " |",
        _rule(3 + 2 * len(names)),
    ]
    for w in ws:
        for i, fee in enumerate(c["fee"] for c in w["models"][0]["costs"]):  # one row per window and fee
            cs = [r["costs"][i] for r in w["models"]]
            pairs = [x for c in cs for x in (f"{c['test_at_val_threshold']['total']:.2f}",
                                             f"{c['test_at_default_05']['total']:.2f}")]
            lines.append(_row([w["window"], f"{fee:.0f}", f"{cs[0]['test_flag_nothing']['total']:.2f}", *pairs]))
    return lines


def capacity_table(b: dict, label=lambda m: m) -> list[str]:
    """share of test fraud dollars caught at each daily budget, amount rule first then each model"""
    c = b.get("capacity")
    if not c:
        return []
    lines = [
        "| alerts per day | rule | alerts | frauds caught | fraud dollars caught | share of fraud dollars |",
        _rule(6),
    ]
    for r in c["results"]:
        rule = "largest amounts" if r["rule"] == "amount" else f"{label(r['rule'])} score"
        lines.append(_row([r["per_day"], rule, r["alerts"], f"{r['caught_frauds']}/{c['total_frauds']}",
                           _money(r["caught_amount"]), f"{100 * r['share_amount_caught']:.1f}%"]))
    return lines


def _days(c: dict) -> str:
    return ", ".join(f"day {d}: {n:,} rows" for d, n in c["rows_by_day"].items())


def _span(c: dict) -> str:
    if len(c["rows_by_day"]) == 1:
        return f"lies inside one day ({_days(c)}), so each budget is spent once"  # the full data case
    return f"covers {len(c['rows_by_day'])} days ({_days(c)}), so each budget is spent once per day"


def to_markdown(b: dict) -> str:
    """every table of a run with the short model names, what the bench prints and the ci summary shows"""
    train, test = b["split"][0], b["split"][2]
    header = METRIC_HEADER.format(ap="AP 95% interval", rec="recall 95% interval")
    lines = [
        f"data: {b['source']} ({b['rows']} rows), test part: {test['rows']} rows, {test['frauds']} frauds, seed {b['seed']}",
        "",
        f"95% intervals from {b['bootstrap_resamples']} stratified bootstrap resamples of the test rows",
        "",
        f"| model {header} fit seconds | score test seconds |",
        _rule(9),
    ]
    for r in b["models"]:  # one metrics row per model
        ts = r["timing_seconds"]
        lines.append(_row([r["model"], *metric_cells(r), ts["fit"], ts["score_test"]]))
    lines += ["", f"| model | review fee {COST_HEADER}", _rule(9)]
    for r in b["models"]:
        for c in r["costs"]:  # one cost row per model and fee
            lines.append(_row([r["model"], f"{c['fee']:.0f}", *cost_cells(c, test["frauds"])]))
    lines += [
        "",
        f"threshold stability: cheapest validation threshold on {b['bootstrap_resamples']} stratified resamples "
        "of the validation rows, and the single-sample and smoothed choices applied to test",
        "",
        *study_table(b),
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


def _readme_timings(b: dict) -> str:
    train, test = b["split"][0], b["split"][2]
    names = [readme_label(r["model"]) for r in b["models"]]
    fit = ", ".join(f"{n} {r['timing_seconds']['fit']:.2f} s" for n, r in zip(names, b["models"]))
    score = ", ".join(f"{r['timing_seconds']['score_test']} s" for r in b["models"])
    boot = ", ".join(f"{r['timing_seconds']['bootstrap']:.1f} s" for r in b["models"])
    study = ", ".join(f"{r['timing_seconds']['threshold_study']:.1f} s" for r in b["models"])
    windows = f" The rolling windows took {b['timing_seconds']['windows']:.1f} s for all models." if b.get("windows") else ""
    return (f"Timings from the same run ({b['machine']}), fitting on the {train['rows']:,} training rows: {fit}. "
            f"Scoring the {test['rows']:,} test rows took {score}. "
            f"The {b['bootstrap_resamples']:,} bootstrap resamples took {boot}; "
            f"the threshold study at three fees took {study}." + windows)


def readme_results(b: dict, cost_model: str = "xgboost") -> str:
    """the readme results tables, built only from a saved benchmark dict so the two cannot drift"""
    test = b["split"][2]
    nothing = b["models"][0]["costs"][0]["test_flag_nothing"]["total"]  # flagging nothing misses every fraud amount
    header = METRIC_HEADER.format(ap="95% interval", rec="95% interval")
    lines = [
        f"Full data, test part = last 20 percent of the timeline: {test['rows']:,} transactions, "
        f"{test['frauds']} frauds, {_money(nothing)} in fraud amount.",
        "",
        f"| model (test part) {header}",
        _rule(7),
    ]
    for r in b["models"]:
        lines.append(_row([readme_label(r["model"]), *metric_cells(r)]))
    lines += [
        "",
        f"Intervals: 2.5 and 97.5 percentiles over {b['bootstrap_resamples']:,} stratified bootstrap resamples "
        f"of the test rows (seed {b['seed']}).",
        "",
        f"Costs with the {readme_label(cost_model)} scores (the bench prints the same table for the other models):",
        "",
        f"| review fee {COST_HEADER}",
        _rule(8),
    ]
    for c in next(r for r in b["models"] if r["model"] == cost_model)["costs"]:  # only the one model here
        lines.append(_row([f"{c['fee']:.0f}", *cost_cells(c, test["frauds"])]))
    lines += [
        "",
        f"How stable is the threshold: each of {b['bootstrap_resamples']:,} stratified resamples of the validation rows "
        "picks its own cheapest threshold, and that threshold is applied to test. The smoothed choice is the alert "
        "count with the lowest mean cost over the same resamples (docs/HOW_IT_WORKS.md, section 10).",
        "",
        *study_table(b, readme_label),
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
            *capacity_table(b, readme_label),
        ]
    if b.get("windows"):
        n = len(b["windows"])
        lines += [
            "",
            f"Rolling windows: the timeline is cut into {n + 2} blocks of about equal row count. Window k trains every "
            "model on blocks 1 to k, picks the threshold on block k + 1 and is tested on block k + 2, so each test "
            f"block is later than everything used to build it. Window {n} is the split in the tables above.",
            "",
            *window_tables(b, readme_label),
        ]
    lines += ["", _readme_timings(b)]
    return "\n".join(lines)
