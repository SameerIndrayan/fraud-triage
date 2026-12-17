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
    # the forest adds up tree votes across threads in whatever order they finish so the last bit can differ (seen 1e-16)
    assert np.allclose(p1, p2, rtol=0, atol=1e-12)


def test_forest_seed_changes_scores(extract):
    # guards against the seed being ignored, for the forest the bootstrap samples depend on it
    s = time_split(extract)
    p1 = models.score(models.fit(models.build("random_forest", s.train["Class"], seed=1), s.train), s.test)
    p2 = models.score(models.fit(models.build("random_forest", s.train["Class"], seed=2), s.train), s.test)
    assert not np.array_equal(p1, p2)
