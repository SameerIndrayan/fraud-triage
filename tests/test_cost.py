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


def test_curve_matches_paper_table_at_fee_50():
    # costs worked out by hand: missed amount + 50 per alert
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=50)
    assert curve["threshold"].tolist() == [np.inf] + SCORE
    assert curve["alerts"].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert curve["total"].tolist() == [460, 410, 460, 490, 540, 290, 340, 390, 400]


def test_best_threshold_at_fee_50_is_040():
    best = cost.best_threshold(Y, SCORE, AMOUNT, fee=50)
    assert best.threshold == 0.40
    assert best.total == 290  # missed 40 + 5 alerts x 50


def test_best_threshold_at_fee_5_flags_everything():
    best = cost.best_threshold(Y, SCORE, AMOUNT, fee=5)
    assert best.threshold == 0.10
    assert best.total == 40


def test_best_threshold_tie_keeps_fewer_alerts():
    # t=0.9 costs 20 missed + 10 fee = 30, t=0.3 costs 0 missed + 30 fee = 30, take 0.9
    best = cost.best_threshold([1, 0, 1], [0.9, 0.6, 0.3], [30, 0, 20], fee=10)
    assert best.threshold == 0.9
    assert best.alerts == 1
    assert best.total == 30


def test_huge_fee_means_flag_nothing():
    best = cost.best_threshold(Y, SCORE, AMOUNT, fee=1e6)
    assert best.threshold == np.inf
    assert best.alerts == 0


def test_tied_scores_are_one_cut_off():
    # two rows share 0.5 so you cannot flag just one of them
    curve = cost.cost_curve([1, 0, 1], [0.5, 0.5, 0.2], [10, 0, 10], fee=1)
    assert curve["threshold"].tolist() == [np.inf, 0.5, 0.2]
    assert curve["alerts"].tolist() == [0, 2, 3]


def test_curve_agrees_with_cost_at_on_extract(extract):
    rng = np.random.default_rng(0)
    score = rng.random(len(extract))
    y, amt = extract["Class"].to_numpy(), extract["Amount"].to_numpy()
    curve = cost.cost_curve(y, score, amt, fee=5)
    for i in [0, 1, 100, 3000, len(curve["threshold"]) - 1]:
        c = cost.cost_at(y, score, amt, curve["threshold"][i], fee=5)
        assert c.alerts == curve["alerts"][i]
        assert c.total == pytest.approx(curve["total"][i])
