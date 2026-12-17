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


def test_xgboost_beats_no_skill_on_extract(extract):
    s = time_split(extract)
    m = models.fit(models.make_xgboost(s.train["Class"]), s.train)
    p = models.score(m, s.test)
    assert p.shape == (len(s.test),)
    assert np.all((p >= 0) & (p <= 1))
    # the extract has about 8 percent fraud, a working model should be far above that
    assert evaluate.average_precision(s.test["Class"], p) > 3 * evaluate.no_skill(s.test["Class"])


def test_same_seed_gives_same_scores(extract):
    s = time_split(extract)
    p1 = models.score(models.fit(models.make_xgboost(s.train["Class"], seed=1), s.train), s.test)
    p2 = models.score(models.fit(models.make_xgboost(s.train["Class"], seed=1), s.train), s.test)
    assert np.allclose(p1, p2)
