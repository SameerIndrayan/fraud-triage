import pytest

from fraud_triage import evaluate

# 6 items ranked by score, frauds at ranks 1, 3 and 4
SCORE = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
Y = [1, 0, 1, 1, 0, 0]


def test_average_precision_by_hand():
    # precision at each fraud: 1/1, 2/3, 3/4 -> mean = 29/36
    assert evaluate.average_precision(Y, SCORE) == pytest.approx(29 / 36)


def test_average_precision_order_of_rows_does_not_matter():
    assert evaluate.average_precision(Y[::-1], SCORE[::-1]) == pytest.approx(29 / 36)


def test_no_skill_is_fraud_rate():
    assert evaluate.no_skill(Y) == pytest.approx(0.5)


def test_recall_at_precision_by_hand():
    # cut-offs: 0.9 -> p 1 r 1/3, 0.8 -> p 1/2, 0.7 -> p 2/3, 0.6 -> p 3/4 r 1
    assert evaluate.recall_at_precision(Y, SCORE, 0.9) == pytest.approx(1 / 3)
    assert evaluate.recall_at_precision(Y, SCORE, 0.75) == pytest.approx(1.0)


def test_precision_at_recall_by_hand():
    # recall reaches 1 first at cut-off 0.6 where precision is 3/4
    assert evaluate.precision_at_recall(Y, SCORE, 0.8) == pytest.approx(0.75)
    assert evaluate.precision_at_recall(Y, SCORE, 0.3) == pytest.approx(1.0)


def test_unreachable_precision_gives_zero_recall():
    assert evaluate.recall_at_precision([0, 1], [0.9, 0.1], 0.9) == 0.0


def test_perfect_ranking():
    s = evaluate.summary([1, 1, 0, 0, 0], [0.9, 0.8, 0.3, 0.2, 0.1])
    assert s["average_precision"] == 1.0
    assert s["recall_at_p90"] == 1.0
    assert s["precision_at_r80"] == 1.0
