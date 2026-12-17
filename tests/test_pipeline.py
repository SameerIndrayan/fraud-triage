import json

import numpy as np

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
    assert r["test_flag_nothing"]["total"] == 130
    assert r["test_flag_nothing"]["threshold"] is None
    assert r["test_at_default_05"]["alerts"] == 2


def test_run_on_extract_end_to_end(extract, tmp_path):
    results, model, scored = pipeline.run(extract, fees=(5.0,))
    assert results["rows"] == 6041 and results["frauds"] == 492
    assert len(scored) == results["split"][2]["rows"]
    c = results["costs"][0]
    # the chosen cut-off can never cost more on validation than flagging nothing, check it on test too
    assert c["test_at_val_threshold"]["total"] <= c["test_flag_nothing"]["total"]
    # hindsight best is the floor for any threshold on test
    assert c["test_hindsight_best"]["total"] <= c["test_at_val_threshold"]["total"]
    hb = cost.best_threshold(scored["Class"], scored["score"], scored["Amount"], 5.0)
    assert np.isclose(hb.total, c["test_hindsight_best"]["total"])
    pipeline.save(results, model, scored, out=tmp_path, tag="t")
    assert json.loads((tmp_path / "results_t.json").read_text())["rows"] == 6041
