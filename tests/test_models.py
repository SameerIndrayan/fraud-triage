import numpy as np
import pytest

from fraud_triage import evaluate, models
from fraud_triage.split import time_split


def test_pos_weight_by_hand():
    assert models.pos_weight([1, 0, 0, 0, 0]) == 4.0


def test_pos_weight_needs_a_fraud():
    with pytest.raises(ValueError):
        models.pos_weight([0, 0, 0])


def test_time_is_not_a_model_feature():
    assert "Time" not in models.MODEL_FEATURES
    assert len(models.MODEL_FEATURES) == 29


def test_registry_lists_three_models_in_order():
    assert list(models.BUILDERS) == ["logistic", "random_forest", "xgboost"]


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        models.build("svm", [0, 1])


def test_builders_use_class_weighting():
    lr = models.build("logistic", [0, 0, 0, 1])
    assert list(lr.named_steps) == ["standardscaler", "logisticregression"]  # scaling happens inside the model
    assert lr.named_steps["logisticregression"].class_weight == "balanced"
    assert models.build("random_forest", [0, 0, 0, 1]).class_weight == "balanced_subsample"
    assert models.build("xgboost", [0, 0, 0, 1]).get_params()["scale_pos_weight"] == 3.0  # 3 legit per fraud


def test_balanced_weight_by_hand():
    # sklearn balanced weight is n / (2 * n_class): 8 rows, 2 frauds -> fraud 8/4 = 2, legit 8/12 = 0.667
    from sklearn.utils.class_weight import compute_class_weight
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=np.array([0] * 6 + [1] * 2))
    assert np.allclose(w, [8 / 12, 2.0])


@pytest.mark.parametrize("name", list(models.BUILDERS))
def test_each_model_beats_no_skill_on_extract(extract, name):
    s = time_split(extract)
    m = models.fit(models.build(name, s.train["Class"]), s.train)
    p = models.score(m, s.test)
    assert p.shape == (len(s.test),)
    assert np.all((p >= 0) & (p <= 1))
    # the extract has about 8 percent fraud overall and 6 percent in its test part, a working model is far above that
    assert evaluate.average_precision(s.test["Class"], p) > 3 * evaluate.no_skill(s.test["Class"])


@pytest.mark.parametrize("name", list(models.BUILDERS))
def test_same_seed_gives_same_scores(extract, name):
    s = time_split(extract)
    p1 = models.score(models.fit(models.build(name, s.train["Class"], seed=1), s.train), s.test)
    p2 = models.score(models.fit(models.build(name, s.train["Class"], seed=1), s.train), s.test)
    assert np.array_equal(p1, p2)  # bit for bit, score sums the forest trees in a fixed order


def test_forest_scores_repeat_bit_for_bit_and_keep_n_jobs(extract):
    s = time_split(extract)
    m = models.fit(models.build("random_forest", s.train["Class"], seed=0), s.train)
    runs = [models.score(m, s.test) for _ in range(5)]  # parallel predict used to drift by 1e-16 between calls
    assert all(np.array_equal(runs[0], r) for r in runs[1:])
    assert m.n_jobs == -1  # score puts the fit setting back


def test_forest_seed_changes_scores(extract):
    # guards against the seed being ignored, for the forest the bootstrap samples depend on it
    s = time_split(extract)
    p1 = models.score(models.fit(models.build("random_forest", s.train["Class"], seed=1), s.train), s.test)
    p2 = models.score(models.fit(models.build("random_forest", s.train["Class"], seed=2), s.train), s.test)
    assert not np.array_equal(p1, p2)


def test_saved_xgboost_reloads_to_the_same_scores(extract, tmp_path):
    sp = time_split(extract)
    model = models.fit(models.build("xgboost", sp.train["Class"]), sp.train)
    model.save_model(tmp_path / "m.json")
    back = models.load_xgboost(tmp_path / "m.json")
    assert np.array_equal(models.score(back, sp.test), models.score(model, sp.test))  # bit for bit, no refit
