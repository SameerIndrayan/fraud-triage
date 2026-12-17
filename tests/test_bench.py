from fraud_triage import bench


def test_bench_on_extract_reports_every_model_fee_and_timing():
    b = bench.run("extract")
    assert b["rows"] == 6041
    assert [r["model"] for r in b["models"]] == ["logistic", "random_forest", "xgboost"]
    for r in b["models"]:
        assert [c["fee"] for c in r["costs"]] == [2.0, 5.0, 20.0]
        assert set(r["timing_seconds"]) == {"fit", "score_test"}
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
    fees = [t for t in tables if "review fee" in t][0].splitlines()[2:]
    assert len(fees) == 3 * 3  # three models times three fees
    assert "from 100 stratified bootstrap resamples" in md


def test_threshold_label():
    assert bench._thr(None) == "flag nothing"
    assert bench._thr(0.123456) == "0.1235"
