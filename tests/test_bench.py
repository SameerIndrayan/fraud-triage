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
    assert set(b["timing_seconds"]) == {"load", "cost_curve_test", "capacity"}
    c = b["capacity"]
    assert c["budgets"] == [50, 100, 200]
    assert len(c["results"]) == 3 * 4  # amount rule plus three models at each budget
    assert [r["rule"] for r in c["results"][:4]] == ["amount", "logistic", "random_forest", "xgboost"]
    for r in c["results"]:
        assert r["alerts"] == sum(min(r["per_day"], k) for k in c["rows_by_day"].values())  # never more than a day has
        assert 0 <= r["caught_amount"] <= c["total_fraud_amount"]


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


def test_windows_on_extract_last_window_matches_main_split():
    b = bench.run("extract", n_boot=20, n_windows=3)
    ws = b["windows"]
    assert [w["window"] for w in ws] == [1, 2, 3]
    assert "windows" in b["timing_seconds"]
    for w in ws:
        assert [r["model"] for r in w["models"]] == ["logistic", "random_forest", "xgboost"]
        assert [c["fee"] for c in w["models"][0]["costs"]] == [2.0, 5.0, 20.0]
    assert ws[0]["split"][2]["time_from"] > ws[0]["split"][1]["time_to"]  # test block after val block
    drop = lambda d: {k: v for k, v in d.items() if k != "part"}  # noqa: E731
    assert drop(ws[1]["split"][1]) == drop(ws[0]["split"][2])  # window 1 test block validates window 2
    assert ws[-1]["split"] == b["split"]  # 3 windows end on the usual 60 20 20 split
    for w_row, main in zip(ws[-1]["models"], b["models"]):
        assert w_row["average_precision"] == main["test_metrics"]["average_precision"]  # same fit, same seed
        assert w_row["costs"] == main["costs"]
    md = bench.to_markdown(b)
    ap = [t for t in md.split("\n\n") if "| AP logistic |" in t][0].splitlines()[2:]
    assert [ln.split("|")[1].strip() for ln in ap] == ["1", "2", "3"]
    cost_rows = [t for t in md.split("\n\n") if "logistic at val choice" in t][0].splitlines()[2:]
    assert len(cost_rows) == 3 * 3  # three windows times three fees


def test_no_window_tables_without_windows():
    assert bench.window_tables({"models": []}) == []


def _window(k, hours, ap, val_cost, cost_05):
    part = lambda rows, frauds, t0, t1: {"rows": rows, "frauds": frauds, "time_from": t0, "time_to": t1}  # noqa: E731
    fee = {"fee": 5.0, "test_flag_nothing": {"total": 999.5}, "test_at_val_threshold": {"total": val_cost},
           "test_at_default_05": {"total": cost_05}}
    return {"window": k, "no_skill": 0.00135,
            "split": [part(1000 * k, 2 * k, 0, 1), part(500, 3, 1, 2), part(500, 4, *hours)],
            "models": [{"model": "logistic", "average_precision": ap, "costs": [fee]}]}


def test_window_tables_hand_checked():
    # 9000 seconds is 2.5 hours and 12600 is 3.5, 0.81234 shows as 0.8123 and 130.456 as 130.46
    b = {"windows": [_window(1, (9000, 12600), 0.81234, 120.0, 130.456), _window(2, (12600, 18000), 0.5, 7.0, 8.0)]}
    lines = bench.window_tables(b, lambda m: "LR")
    assert lines[0] == ("| window | train rows (frauds) | val rows (frauds) | test hours | test rows (frauds) "
                        "| no-skill | AP LR |")
    assert lines[1] == "|---|---|---|---|---|---|---|"
    assert lines[2] == "| 1 | 1,000 (2) | 500 (3) | 2.5 to 3.5 | 500 (4) | 0.0014 | 0.8123 |"
    assert lines[3] == "| 2 | 2,000 (4) | 500 (3) | 3.5 to 5.0 | 500 (4) | 0.0014 | 0.5000 |"
    assert lines[5] == "| window | review fee | cost flagging nothing | LR at val choice | LR at 0.5 |"
    assert lines[7] == "| 1 | 5 | 999.50 | 120.00 | 130.46 |"
    assert lines[8] == "| 2 | 5 | 999.50 | 7.00 | 8.00 |"


def test_capacity_table_hand_checked():
    # two budgets, amount rule and one model, 3 frauds worth 1,500.50 in total
    c = {"budgets": [1, 2], "rows_by_day": {"1": 10}, "hours": [40.25, 47.96], "total_frauds": 3,
         "total_fraud_amount": 1500.5,
         "results": [{"per_day": 1, "rule": "amount", "alerts": 1, "caught_frauds": 0, "caught_amount": 0.0,
                      "share_amount_caught": 0.0},
                     {"per_day": 1, "rule": "xgboost", "alerts": 1, "caught_frauds": 1, "caught_amount": 1000.0,
                      "share_amount_caught": 1000 / 1500.5},
                     {"per_day": 2, "rule": "amount", "alerts": 2, "caught_frauds": 1, "caught_amount": 500.5,
                      "share_amount_caught": 500.5 / 1500.5},
                     {"per_day": 2, "rule": "xgboost", "alerts": 2, "caught_frauds": 2, "caught_amount": 1500.5,
                      "share_amount_caught": 1.0}]}
    lines = bench.capacity_table({"capacity": c}, lambda m: bench.LABELS[m])
    assert lines[0] == "| alerts per day | rule | alerts | frauds caught | fraud dollars caught | share of fraud dollars |"
    assert lines[2] == "| 1 | largest amounts | 1 | 0/3 | 0.00 | 0.0% |"
    assert lines[3] == "| 1 | XGBoost score | 1 | 1/3 | 1,000.00 | 66.6% |"  # 1000 / 1500.5 = 0.66644
    assert lines[4] == "| 2 | largest amounts | 2 | 1/3 | 500.50 | 33.4% |"  # 500.5 / 1500.5 = 0.33356
    assert lines[5] == "| 2 | XGBoost score | 2 | 2/3 | 1,500.50 | 100.0% |"
    assert bench._span(c) == "lies inside one day (day 1: 10 rows), so each budget is spent once"
    two = dict(c, rows_by_day={"0": 4, "1": 1200})
    assert bench._span(two) == "covers 2 days (day 0: 4 rows, day 1: 1,200 rows), so each budget is spent once per day"
    assert bench.capacity_table({}) == []


def _tiny_full():
    b = _tiny()
    b.update(source="extract", rows=20000, timing_seconds={"load": 0.25, "cost_curve_test": 0.01})  # what to_markdown also reads
    return b


def test_summary_text_hand_checked():
    text = bench.summary_text(_tiny_full())
    lines = text.splitlines()
    assert lines[0] == "## benchmark, extract data"
    assert lines[1] == ""  # github needs the blank line before the first table line
    assert lines[2] == "data: extract (20000 rows), test part: 4000 rows, 4 frauds, seed 0"
    assert "| logistic | 0.7000 | 0.610 to 0.889 | 0.0013 | 0.7500 | 0.500 to 1.000 | 0.5000 | 1.5 | 0.0123 |" in lines
    assert "| xgboost | 2 | 0.1235 | 10 | 3/4 | 400.00 | 600.25 | 1234.50 | 6.00 (0.9000) |" in lines
    assert text.endswith("per model in the first table\n\n")  # ends apart from whatever comes next


def test_write_summary_appends(tmp_path):
    f = tmp_path / "summary.md"
    f.write_text("## tests\n\nall passed\n\n")  # an earlier step wrote here first
    bench.write_summary(_tiny_full(), f)
    bench.write_summary(_tiny_full(), f)
    text = f.read_text()
    assert text.startswith("## tests\n\nall passed\n\n## benchmark, extract data\n")  # earlier text kept
    assert text.count("## benchmark, extract data") == 2


def test_summary_path_prefers_the_argument():
    env = {"GITHUB_STEP_SUMMARY": "/tmp/gh_summary"}
    assert bench.summary_path("out.md", env) == "out.md"
    assert bench.summary_path("", env) == "/tmp/gh_summary"
    assert bench.summary_path("", {}) is None
    assert bench.summary_path("", {"GITHUB_STEP_SUMMARY": ""}) is None


def test_main_summary_flag_writes_the_printed_tables(tmp_path, monkeypatch, capsys):
    f = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(f))
    monkeypatch.setattr("sys.argv", ["bench", "--data", "extract", "--n-boot", "20", "--summary"])
    bench.main()
    printed = capsys.readouterr().out
    text = f.read_text()
    assert text.startswith("## benchmark, extract data\n\ndata: extract (6041 rows)")
    assert printed.strip() in text  # the summary holds exactly the tables the step printed


def test_main_summary_without_path_or_env_stops_early(monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr("sys.argv", ["bench", "--data", "extract", "--summary"])
    monkeypatch.setattr(bench, "run", lambda *a, **k: pytest.fail("ran the benchmark before checking the path"))
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert e.value.code == 2  # argparse usage error
