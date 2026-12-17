import json

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from fraud_triage import explain, models
from fraud_triage.pipeline import REPORTS, score_parts


def _stump():
    # 8 rows, only V14 differs: 6 rows at 0 (1 fraud) and 2 rows at 1 (both fraud)
    X = pd.DataFrame(0.0, index=range(8), columns=models.MODEL_FEATURES)
    X.loc[6:, "V14"] = 1.0
    y = [0, 0, 0, 0, 0, 1, 1, 1]
    m = XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=0, min_child_weight=0,
                      base_score=0.5, tree_method="exact")  # one split, no shrinkage, start margin log(0.5/0.5) = 0
    return m.fit(X, y), X


def test_stump_shap_worked_by_hand():
    m, X = _stump()
    res = explain.shap_values(m, X)
    # start p = 0.5 so gradient p - y is 0.5 for legit and -0.5 for fraud, hessian p(1 - p) = 0.25 per row
    # left leaf V14 = 0: G = 5 * 0.5 - 0.5 = 2, H = 6 * 0.25 = 1.5, leaf = -G / H = -4/3
    # right leaf V14 = 1: G = -1, H = 0.5, leaf = 2
    assert explain.raw_margin(m, X) == pytest.approx([-4 / 3] * 6 + [2] * 2, abs=1e-6)
    # base = cover weighted leaf mean = (1.5 * -4/3 + 0.5 * 2) / 2 = -0.5
    assert res.base_value == pytest.approx(-0.5, abs=1e-6)
    # shap for V14 = own leaf - base: -4/3 + 0.5 = -5/6 and 2 + 0.5 = 2.5
    j = models.MODEL_FEATURES.index("V14")
    assert res.values[:, j] == pytest.approx([-5 / 6] * 6 + [2.5] * 2, abs=1e-6)
    assert np.abs(np.delete(res.values, j, axis=1)).max() == 0  # unused features get exactly 0


def test_stump_global_ranking_by_hand():
    m, X = _stump()
    rank = explain.global_ranking(explain.shap_values(m, X))
    # mean |shap| of V14 = (6 * 5/6 + 2 * 2.5) / 8 = 10 / 8 = 1.25
    assert rank.loc[0, "feature"] == "V14"
    assert rank.loc[0, "mean_abs_shap"] == pytest.approx(1.25, abs=1e-6)
    assert rank.loc[0, "share"] == pytest.approx(1.0)
    rest = rank["feature"].tolist()[1:]
    assert rest == [f for f in models.MODEL_FEATURES if f != "V14"]  # all zero ties keep the model column order


def test_ranking_sorts_toy_matrix():
    res = explain.ShapResult(values=np.array([[1.0, -3.0, 0.5], [-1.0, 1.0, 0.5]]), base_value=0.0,
                             features=["a", "b", "c"])
    rank = explain.global_ranking(res)
    # mean |shap|: a = 1, b = 2, c = 0.5, total 3.5
    assert rank["feature"].tolist() == ["b", "a", "c"]
    assert rank["mean_abs_shap"].tolist() == [2.0, 1.0, 0.5]
    assert rank["share"].to_numpy() == pytest.approx([2 / 3.5, 1 / 3.5, 0.5 / 3.5])
    assert rank["rank"].tolist() == [1, 2, 3]


@pytest.fixture(scope="module")
def fitted(extract):
    _, model, _, test = score_parts(extract, seed=0, name="xgboost")  # same fit the app and benchmark use
    return model, test


def test_shap_plus_base_adds_up_to_raw_margin(fitted):
    model, test = fitted
    rows = test.sample(200, random_state=0)  # a sample of test rows, frauds and legit mixed
    X = rows[models.MODEL_FEATURES]
    res = explain.shap_values(model, X)
    margin = explain.raw_margin(model, X)
    assert res.values.shape == (200, 29)
    assert res.values.sum(axis=1) + res.base_value == pytest.approx(margin, abs=1e-4)  # float32 trees, so not exact
    prob = models.score(model, rows)
    assert 1 / (1 + np.exp(-margin)) == pytest.approx(prob, abs=1e-6)  # margin really is the logit of the app score


def test_real_ranking_sorted_and_covers_all_29(fitted):
    model, test = fitted
    rank = explain.global_ranking(explain.shap_values(model, test))
    assert len(rank) == 29
    assert sorted(rank["feature"]) == sorted(models.MODEL_FEATURES)  # every model feature once, Time not among them
    assert np.all(np.diff(rank["mean_abs_shap"].to_numpy()) <= 0)  # largest first
    assert rank["share"].sum() == pytest.approx(1.0)


def test_summary_figure_bars_and_dots(fitted):
    model, test = fitted
    X = test[models.MODEL_FEATURES]
    res = explain.shap_values(model, X)
    ax_bar, ax_dot = explain.summary_figure(res, X, top_k=10).axes[:2]
    assert len(ax_bar.patches) == 29  # one bar per feature
    widths = [p.get_width() for p in ax_bar.patches][::-1]  # drawn bottom up
    assert widths == pytest.approx(explain.global_ranking(res)["mean_abs_shap"].tolist())
    assert len(ax_dot.collections) == 10  # one dot strip per top feature
    assert len(ax_dot.collections[0].get_offsets()) == len(X)


def test_main_writes_png_and_json(tmp_path, monkeypatch):
    img, js = tmp_path / "s.png", tmp_path / "s.json"
    monkeypatch.setattr("sys.argv", ["explain", "--data", "extract", "--img", str(img), "--json", str(js)])
    explain.main()
    assert img.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    out = json.loads(js.read_text())
    assert out["max_additivity_gap"] < 1e-4
    assert len(out["ranking"]) == 29


def test_saved_full_ranking_is_sorted_and_complete():
    out = json.loads((REPORTS / "shap_global_full.json").read_text())  # committed output of the full data run
    assert out["source"] == "full" and out["rows_explained"] == 56962 and out["frauds_explained"] == 75
    vals = [r["mean_abs_shap"] for r in out["ranking"]]
    assert vals == sorted(vals, reverse=True)
    assert sorted(r["feature"] for r in out["ranking"]) == sorted(models.MODEL_FEATURES)


def test_readme_shap_table_matches_saved_json():
    out = json.loads((REPORTS / "shap_global_full.json").read_text())
    by_feat = {r["feature"]: r for r in out["ranking"]}
    text = (REPORTS.parent / "README.md").read_text()
    lines = text.split("### Which features drive the XGBoost score")[1].splitlines()
    rows = [ln.strip("|").split("|") for ln in lines if ln.startswith("| ") and ln[2].isdigit()]
    assert len(rows) == 6
    for cells in rows:
        rank, feat, mean_abs, share, fraud, legit = (c.strip() for c in cells)
        r = by_feat[feat]
        assert int(rank) == r["rank"]
        assert mean_abs == f"{r['mean_abs_shap']:.4f}"
        assert share == f"{r['share']:.1%}"
        assert fraud == f"{r['mean_shap_fraud']:+.3f}" and legit == f"{r['mean_shap_legit']:+.3f}"
    assert f"base value ({out['base_value']:.4f})" in text  # quoted base value is the saved one
