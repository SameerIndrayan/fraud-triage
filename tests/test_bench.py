import pytest

from fraud_triage import bench, tables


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
    md = tables.to_markdown(b)
    blocks = md.split("\n\n")
    metric = [t for t in blocks if "AP 95% interval" in t][0].splitlines()[2:]  # skip header and rule
    assert [ln.split("|")[1].strip() for ln in metric] == ["logistic", "random_forest", "xgboost"]
    assert all(" to " in ln.split("|")[3] for ln in metric)  # interval column is filled
    fees = [t for t in blocks if "review fee | threshold" in t][0].splitlines()[2:]
    assert len(fees) == 3 * 3  # three models times three fees
    study = [t for t in blocks if "smoothed choice: threshold" in t][0].splitlines()[2:]
    assert len(study) == 3 * 3
    assert "from 100 stratified bootstrap resamples" in md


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
    md = tables.to_markdown(b)
    ap = [t for t in md.split("\n\n") if "| AP logistic |" in t][0].splitlines()[2:]
    assert [ln.split("|")[1].strip() for ln in ap] == ["1", "2", "3"]
    cost_rows = [t for t in md.split("\n\n") if "logistic at val choice" in t][0].splitlines()[2:]
    assert len(cost_rows) == 3 * 3  # three windows times three fees


def _tiny_full(tiny):
    b = tiny
    b.update(source="extract", rows=20000, timing_seconds={"load": 0.25, "cost_curve_test": 0.01})  # what to_markdown also reads
    return b


def test_summary_text_hand_checked(tiny):
    text = bench.summary_text(_tiny_full(tiny))
    lines = text.splitlines()
    assert lines[0] == "## benchmark, extract data"
    assert lines[1] == ""  # github needs the blank line before the first table line
    assert lines[2] == "data: extract (20000 rows), test part: 4000 rows, 4 frauds, seed 0"
    assert "| logistic | 0.7000 | 0.610 to 0.889 | 0.0013 | 0.7500 | 0.500 to 1.000 | 0.5000 | 1.5 | 0.0123 |" in lines
    assert "| xgboost | 2 | 0.1235 | 10 | 3/4 | 400.00 | 600.25 | 1234.50 | 6.00 (0.9000) |" in lines
    assert text.endswith("per model in the first table\n\n")  # ends apart from whatever comes next


def test_write_summary_appends(tmp_path, tiny):
    f = tmp_path / "summary.md"
    f.write_text("## tests\n\nall passed\n\n")  # an earlier step wrote here first
    bench.write_summary(_tiny_full(tiny), f)
    bench.write_summary(_tiny_full(tiny), f)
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
