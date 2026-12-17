import numpy as np
import pytest

from fraud_triage import cost

# 8 row table worked out on paper, scores already sorted high to low
SCORE = [0.95, 0.80, 0.70, 0.60, 0.40, 0.30, 0.20, 0.10]
Y = [1, 0, 1, 0, 1, 0, 0, 1]
AMOUNT = [100, 50, 20, 10, 300, 5, 7, 40]


def test_cost_at_half_with_fee_5():
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=0.5, fee=5)
    assert c.alerts == 4  # rows 0-3
    assert c.caught_frauds == 2  # rows 0 and 2
    assert c.caught_amount == 120  # 100 + 20
    assert c.missed_frauds == 2  # rows 4 and 7
    assert c.missed_amount == 340  # 300 + 40
    assert c.review_cost == 20  # 4 alerts x 5
    assert c.total == 360


def test_threshold_equal_to_a_score_flags_that_row():
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=0.40, fee=1)
    assert c.alerts == 5
    assert c.missed_amount == 40


def test_flag_nothing_costs_all_fraud_amount():
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=np.inf, fee=5)
    assert c.alerts == 0
    assert c.total == 460  # 100 + 20 + 300 + 40


def test_flag_everything_costs_only_fees():
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=0.0, fee=5)
    assert c.missed_amount == 0
    assert c.total == 40  # 8 alerts x 5


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cost.cost_at([1, 0], [0.1], [1, 2], 0.5, 1)
