import json

import numpy as np
import pytest

from fraud_triage import cost, pipeline


def test_fee_report_by_hand():
    # val: frauds at 0.9 (amount 100) and 0.3 (amount 5), fee 10
    # cut 0.9 costs 5 + 10 = 15, cut 0.3 costs 0 + 30 = 30, nothing costs 105 -> 0.9
    y_val, s_val, a_val = [1, 0, 1], [0.9, 0.6, 0.3], [100, 1, 5]
    # test: same cut applied, fraud at 0.95 caught, fraud at 0.2 missed (amount 50)
    y_t, s_t, a_t = [1, 0, 1, 0], [0.95, 0.92, 0.2, 0.1], [80, 3, 50, 2]
    r = pipeline.fee_report(y_val, s_val, a_val, y_t, s_t, a_t, fee=10)
    assert r["val_threshold"] == 0.9
    t = r["test_at_val_threshold"]
    assert (t["alerts"], t["missed_amount"], t["total"]) == (2, 50, 70)
    assert (t["precision"], t["recall"]) == (0.5, 0.5)  # 1 fraud in 2 alerts, 1 of 2 frauds
    assert r["test_flag_nothing"]["precision"] is None and r["test_flag_nothing"]["recall"] == 0.0
    assert r["test_flag_nothing"]["total"] == 130
    assert r["test_flag_nothing"]["threshold"] is None
    assert r["test_at_default_05"]["alerts"] == 2



def test_threshold_study_on_the_lucky_outlier():
    # val is the lucky outlier case from test_cost: single choice 0.6, smoothed 0.9
    y_val, s_val, a_val = [1, 0, 0, 1, 0], [0.9, 0.8, 0.7, 0.6, 0.5], [100, 0, 0, 35, 0]
    # test: fraud 50 at 0.95, legit at 0.85 and 0.62, fraud 30 at 0.61
    y_t, s_t, a_t = [1, 0, 0, 1], [0.95, 0.85, 0.62, 0.61], [50, 0, 0, 30]
    r = pipeline.threshold_study(y_val, s_val, a_val, y_t, s_t, a_t, fee=10, n=2000, seed=0)
    assert r["single"]["threshold"] == 0.6 and r["single"]["val_alerts"] == 4
    assert r["single"]["test"]["total"] == 40  # cut 0.6 flags all 4 test rows, nothing missed
    assert r["smoothed"]["threshold"] == 0.9 and r["smoothed"]["val_alerts"] == 1
    assert r["smoothed"]["test"]["total"] == 40  # cut 0.9 flags the 50, misses 30, one fee of 10
    assert r["test_cost_at_default_05"] == 40
    assert r["val_threshold_q"][0] == 0.6 and r["val_threshold_q"][2] == 0.9
    assert r["test_cost_q"][0] == 40 and r["test_cost_q"][2] == 40
    json.dumps(r)  # must be saveable, flag nothing comes out as none

def test_run_on_extract_end_to_end(extract, tmp_path):
    results, fitted, scored = pipeline.run(extract, fees=(5.0,))
    assert results["rows"] == 6041 and results["frauds"] == 492
    assert [r["model"] for r in results["models"]] == ["logistic", "random_forest", "xgboost"]
    assert set(fitted) == {"logistic", "random_forest", "xgboost"}
    assert len(scored) == results["split"][2]["rows"]
    for r in results["models"]:
        c = r["costs"][0]
        # flagging nothing costs the same for every model, it does not depend on scores
        assert c["test_flag_nothing"]["total"] == results["models"][0]["costs"][0]["test_flag_nothing"]["total"]
        # hindsight best is the floor for any threshold on test
        assert c["test_hindsight_best"]["total"] <= c["test_at_val_threshold"]["total"]
        col = scored[f"score_{r['model']}"]
        hb = cost.best_threshold(scored["Class"], col, scored["Amount"], 5.0)
        assert np.isclose(hb.total, c["test_hindsight_best"]["total"])
    pipeline.save(results, fitted, scored, out=tmp_path, tag="t")
    assert json.loads((tmp_path / "results_t.json").read_text())["rows"] == 6041


def test_all_models_see_the_same_test_rows(extract):
    *_, test_lr = pipeline.score_parts(extract, name="logistic")
    *_, test_xgb = pipeline.score_parts(extract, name="xgboost")
    assert test_lr.index.equals(test_xgb.index)


def test_run_is_repeatable_with_the_same_seed(extract):
    a, _, _ = pipeline.run(extract, fees=(5.0,), seed=3)
    b, _, _ = pipeline.run(extract, fees=(5.0,), seed=3)
    for ra, rb in zip(a["models"], b["models"]):
        assert np.isclose(ra["test_metrics"]["average_precision"], rb["test_metrics"]["average_precision"])
        assert ra["costs"][0]["val_threshold"] == pytest.approx(rb["costs"][0]["val_threshold"], abs=1e-12)
