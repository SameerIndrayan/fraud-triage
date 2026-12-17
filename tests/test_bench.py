from fraud_triage import bench


def test_bench_on_extract_reports_all_fees_and_timings():
    b = bench.run("extract")
    assert b["rows"] == 6041
    assert [c["fee"] for c in b["costs"]] == [2.0, 5.0, 20.0]
    assert set(b["timing_seconds"]) == {"load", "fit_xgboost", "score_test", "cost_curve_test"}
    md = bench.to_markdown(b)
    assert "average precision (PR-AUC)" in md
    assert md.count("\n| ") >= 9  # 2 header rows + 4 metrics + header + 3 fee rows


def test_threshold_label():
    assert bench._thr(None) == "flag nothing"
    assert bench._thr(0.123456) == "0.1235"
