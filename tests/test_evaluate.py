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


def test_perfect_ranker_interval_is_one_one():
    y = [1] * 5 + [0] * 20
    s = [0.9 + i / 100 for i in range(5)] + [i / 100 for i in range(20)]  # every fraud above every legit row
    assert evaluate.bootstrap_ci(y, s, evaluate.average_precision, n=200, seed=0) == (1.0, 1.0)
    assert evaluate.bootstrap_ci(y, s, evaluate.recall_at_p90, n=200, seed=0) == (1.0, 1.0)


def test_every_resample_keeps_the_fraud_count():
    y = [1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    vals = evaluate.bootstrap_values(y, [0.5] * 10, lambda yy, ss: yy.sum(), n=50, seed=3)
    assert (vals == 2).all()  # stratified, so never a resample with 0 or 4 frauds


def _mean_fraud_score(yy, ss):
    return float(ss[yy == 1].mean())


def test_percentile_logic_by_hand_with_fixed_seed():
    # two frauds scored 0 and 1, so a resample of two frauds has mean 0 (both 0), 0.5 (one each) or 1 (both 1)
    y, s = [1, 1, 0], [0.0, 1.0, 0.5]
    vals = evaluate.bootstrap_values(y, s, _mean_fraud_score, n=40, seed=7)
    assert sorted(set(vals)) == [0.0, 0.5, 1.0]
    assert [(vals == v).sum() for v in (0.0, 0.5, 1.0)] == [10, 18, 12]  # counted once for seed 7
    # sorted: index 0-9 are 0, 10-27 are 0.5, 28-39 are 1
    # level 0.5 -> 25th percentile at position 0.25 * 39 = 9.75 -> 0 + 0.75 * (0.5 - 0) = 0.375
    # 75th percentile at position 0.75 * 39 = 29.25 -> index 29 and 30 are both 1 -> 1
    assert evaluate.bootstrap_ci(y, s, _mean_fraud_score, n=40, seed=7, level=0.5) == pytest.approx((0.375, 1.0))
    # level 0.95 -> positions 0.975 and 38.025 land inside the runs of 0 and of 1
    assert evaluate.bootstrap_ci(y, s, _mean_fraud_score, n=40, seed=7) == (0.0, 1.0)


def test_same_seed_same_interval():
    y, s = Y * 5, SCORE * 5
    a = evaluate.bootstrap_ci(y, s, evaluate.average_precision, n=100, seed=1)
    assert a == evaluate.bootstrap_ci(y, s, evaluate.average_precision, n=100, seed=1)
    assert a[0] <= evaluate.average_precision(y, s) <= a[1]


def test_bootstrap_needs_frauds():
    with pytest.raises(ValueError):
        evaluate.bootstrap_ci([0, 0, 0], [0.1, 0.2, 0.3], evaluate.average_precision)


def test_intervals_cover_ap_and_recall_at_p90():
    out = evaluate.intervals(Y * 5, SCORE * 5, n=50, seed=0)
    assert set(out) == {"average_precision", "recall_at_p90"}
    assert all(len(v) == 2 and v[0] <= v[1] for v in out.values())
