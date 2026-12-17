from fraud_triage import bench


def test_bench_on_extract_reports_every_model_fee_and_timing():
    b = bench.run("extract")
    assert b["rows"] == 6041
    assert [r["model"] for r in b["models"]] == ["logistic", "random_forest", "xgboost"]
    for r in b["models"]:
        assert [c["fee"] for c in r["costs"]] == [2.0, 5.0, 20.0]
        assert set(r["timing_seconds"]) == {"fit", "score_test"}
    assert set(b["timing_seconds"]) == {"load", "cost_curve_test"}


def test_markdown_has_one_metrics_row_per_model():
    b = bench.run("extract")
    md = bench.to_markdown(b)
    rows = [ln for ln in md.splitlines() if ln.startswith("| ")]
    metric_rows = [ln for ln in rows if ln.count("|") == 8 and not ln.startswith("| model")]  # 7 columns
    assert [ln.split("|")[1].strip() for ln in metric_rows] == ["logistic", "random_forest", "xgboost"]
    fee_rows = [ln for ln in rows if ln.count("|") == 10 and not ln.startswith("| model")]  # 9 columns
    assert len(fee_rows) == 3 * 3  # three models times three fees


def test_threshold_label():
    assert bench._thr(None) == "flag nothing"
    assert bench._thr(0.123456) == "0.1235"
