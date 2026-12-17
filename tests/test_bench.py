import pytest

from fraud_triage import bench


def test_bench_on_extract_reports_every_model_fee_and_timing():
    b = bench.run("extract")
    assert b["rows"] == 6041
    assert [r["model"] for r in b["models"]] == ["logistic", "random_forest", "xgboost"]
    for r in b["models"]:
        assert [c["fee"] for c in r["costs"]] == [2.0, 5.0, 20.0]
        assert set(r["timing_seconds"]) == {"fit", "score_test", "bootstrap", "threshold_study"}
        assert [s["fee"] for s in r["threshold_study"]] == [2.0, 5.0, 20.0]
        for s, c in zip(r["threshold_study"], r["costs"]):
            assert s["single"]["threshold"] == c["val_threshold"]  # same single-sample choice as the cost table
            assert s["single"]["test"]["total"] == c["test_at_val_threshold"]["total"]
            lo, mid, hi = s["test_cost_q"]
            assert lo <= mid <= hi
        for k in ("average_precision", "recall_at_p90"):
            lo, hi = r["test_intervals_95"][k]
            assert lo <= r["test_metrics"][k] <= hi  # point value sits inside its own interval here
    assert set(b["timing_seconds"]) == {"load", "cost_curve_test"}


def test_markdown_has_one_metrics_row_per_model():
    b = bench.run("extract", n_boot=100)
    md = bench.to_markdown(b)
    tables = md.split("\n\n")
    metric = [t for t in tables if "AP 95% interval" in t][0].splitlines()[2:]  # skip header and rule
    assert [ln.split("|")[1].strip() for ln in metric] == ["logistic", "random_forest", "xgboost"]
    assert all(" to " in ln.split("|")[3] for ln in metric)  # interval column is filled
    fees = [t for t in tables if "review fee | threshold" in t][0].splitlines()[2:]
    assert len(fees) == 3 * 3  # three models times three fees
    study = [t for t in tables if "smoothed choice: threshold" in t][0].splitlines()[2:]
    assert len(study) == 3 * 3
    assert "from 100 stratified bootstrap resamples" in md


def test_threshold_label():
    assert bench._thr(None) == "flag nothing"
    assert bench._thr(0.123456) == "0.1235"


def _cost(thr, alerts, caught, total):
    return {"threshold": thr, "alerts": alerts, "caught_frauds": caught, "total": total}


def _tiny():
    # hand made benchmark dict, two models and one fee, numbers picked so the rounding is easy to check by eye
    nothing = _cost(None, 0, 0, 1234.5)
    costs = [{"fee": 2.0, "val_threshold": 0.12345, "test_at_val_threshold": _cost(0.12345, 10, 3, 400.0),
              "test_at_default_05": _cost(0.5, 4, 2, 600.25), "test_flag_nothing": nothing,
              "test_hindsight_best": _cost(0.9, 3, 3, 6.0)}]
    study = [{"fee": 2.0, "resamples": 1000, "val_threshold_q": [0.01234, 0.5, None], "val_alerts_q": [0, 40, 400],
              "test_cost_q": [10.0, 20.5, 1234.5], "single": {"threshold": 0.5, "val_alerts": 40, "test": _cost(0.5, 4, 2, 600.25)},
              "smoothed": {"threshold": 0.98765, "val_alerts": 7, "test": _cost(0.98765, 2, 2, 8.004)},
              "test_cost_at_default_05": 600.25}]
    row = lambda name, ap: {  # noqa: E731
        "model": name,
        "test_metrics": {"average_precision": ap, "no_skill": 0.00125, "recall_at_p90": 0.75, "precision_at_r80": 0.5},
        "test_intervals_95": {"average_precision": [0.61, 0.8888], "recall_at_p90": [0.5, 1.0]},
        "costs": costs,
        "threshold_study": study,
        "timing_seconds": {"fit": 1.5, "score_test": 0.0123, "bootstrap": 9.96, "threshold_study": 4.04},
    }
    return {
        "seed": 0, "bootstrap_resamples": 1000, "machine": "Linux x86_64, python 3.11.0",
        "split": [{"part": "train", "rows": 12000}, {"part": "val", "rows": 4000},
                  {"part": "test", "rows": 4000, "frauds": 4}],
        "models": [row("logistic", 0.70004), row("xgboost", 0.81236)],
    }


def test_readme_results_hand_checked():
    lines = bench.readme_results(_tiny()).splitlines()
    assert lines[0] == ("Full data, test part = last 20 percent of the timeline: 4,000 transactions, 4 frauds, "
                        "1,234.50 in fraud amount.")
    assert lines[4] == "| logistic regression | 0.7000 | 0.610 to 0.889 | 0.0013 | 0.7500 | 0.500 to 1.000 | 0.5000 |"
    assert lines[5].startswith("| XGBoost | 0.8124 |")  # 0.81236 rounds up at the fourth place
    assert "over 1,000 stratified bootstrap resamples of the test rows (seed 0)" in lines[7]
    assert lines[13] == "| 2 | 0.1235 | 10 | 3/4 | 400.00 | 600.25 | 1234.50 | 6.00 (0.9000) |"
    assert "each of 1,000 stratified resamples of the validation rows" in lines[15]
    # 0.01234 shows as 0.0123, none is flag nothing, 8.004 rounds down to 8.00
    assert lines[19] == ("| logistic regression | 2 | 0.0123 / 0.5000 / flag nothing | 0 / 40 / 400 "
                         "| 10.00 / 20.50 / 1234.50 | 0.5000, 600.25 | 0.9877 (7), 8.00 | 600.25 |")
    assert lines[20].startswith("| XGBoost | 2 |")
    assert lines[-1] == ("Timings from the same run (Linux x86_64, python 3.11.0), fitting on the 12,000 training rows: "
                         "logistic regression 1.50 s, XGBoost 1.50 s. Scoring the 4,000 test rows took 0.0123 s, "
                         "0.0123 s. The 1,000 bootstrap resamples took 10.0 s, 10.0 s; "
                         "the threshold study at three fees took 4.0 s, 4.0 s.")


def test_replace_block_keeps_text_outside_markers():
    text = f"intro\n{bench.START}\nold table\n{bench.END}\noutro\n"
    new = bench.replace_block(text, "new table")
    assert new == f"intro\n{bench.START}\nnew table\n{bench.END}\noutro\n"
    assert bench.readme_block(new) == "new table"
    with pytest.raises(ValueError):
        bench.replace_block("no markers here", "x")
