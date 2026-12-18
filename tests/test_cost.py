import itertools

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


def test_precision_and_recall_at_half_by_hand():
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=0.5, fee=5)
    assert c.precision == 0.5  # 2 frauds in 4 alerts
    assert c.recall == 0.5  # 2 of the 4 frauds caught
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=0.4, fee=5)
    assert c.precision == 0.6  # 3 frauds in 5 alerts
    assert c.recall == 0.75  # 3 of 4
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=0.1, fee=5)
    assert c.precision == 0.5 and c.recall == 1.0  # flag all 8, all 4 frauds


def test_precision_undefined_when_nothing_flagged():
    c = cost.cost_at(Y, SCORE, AMOUNT, threshold=np.inf, fee=5)
    assert c.precision is None  # 0 alerts, no share to take
    assert c.recall == 0.0
    c = cost.cost_at([0, 0], [0.9, 0.1], [1, 1], threshold=0.5, fee=5)
    assert c.recall is None and c.precision == 0.0  # no frauds at all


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


# lucky outlier case: fraud of 100 at the top, fraud of 35 sitting below two legit rows, fee 10
LS = [0.9, 0.8, 0.7, 0.6, 0.5]
LY = [1, 0, 0, 1, 0]
LA = [100, 0, 0, 35, 0]


def _all_resamples():
    # stratified bootstrap draws 2 of the 2 frauds and 3 of the 3 legit rows with replacement, 4 x 27 = 108 equally likely
    for f in itertools.product([0, 3], repeat=2):
        for g in itertools.product([1, 2, 4], repeat=3):
            yield np.array(f + g)


def test_lucky_outlier_single_sample_curve():
    curve = cost.cost_curve(LY, LS, LA, fee=10)
    assert curve["total"].tolist() == [135, 45, 55, 65, 40, 50]  # paper: 4 alerts catch both frauds for 40
    assert cost.best_threshold(LY, LS, LA, fee=10).threshold == 0.6  # the dip that needs the 35 right at the cut


def test_exact_mean_cost_of_one_alert_by_hand():
    # fraud draws (100,100) p 1/4: cut 0.9 flags both copies, cost 20
    # one 100 and one 35, p 1/2: cut 0.9 flags one copy, 35 missed, cost 45
    # (35,35) p 1/4, over the 27 legit draws: 19 have the 0.8 row, cost 70 + 10 x copies, copies sum to 27 -> 1600
    # 7 more have 0.7 but not 0.8, copies sum to 12 -> 7 x 70 + 120 = 610, the last draw is all 0.5 rows, cut 0.6, cost 20
    # mean = (27 x 20 + 54 x 45 + 1600 + 610 + 20) / 108 = 5200 / 108
    S, Y, A = map(np.array, (LS, LY, LA))
    sums = np.zeros(6)
    for idx in _all_resamples():
        top = np.sort(S[idx])[::-1]
        for k in range(6):  # k alerts means cut at the k-th highest score of the resample
            sums[k] += cost.cost_at(Y[idx], S[idx], A[idx], np.inf if k == 0 else top[k - 1], fee=10).total
    assert sums[1] == 5200
    assert sums[4] == 5290  # the single-sample winner is worse on average, 48.98 vs 48.15
    assert sums[0] == 108 * 135 and sums[5] == 108 * 50  # flag nothing and flag everything average to the plain cost
    mc = cost.bootstrap_alert_cost(LY, LS, LA, fee=10, n=20000, seed=0)
    assert mc["alerts"].tolist() == [0, 1, 2, 3, 4, 5]
    assert mc["mean_total"] == pytest.approx(sums / 108, abs=0.5)  # monte carlo close to the exact enumeration
    assert mc["mean_total"][5] == 50  # flagging every row costs 5 x 10 in every resample


def test_fixed_score_cutoff_averages_back_to_plain_cost():
    # why the smoothed chooser fixes the alert count: at a fixed score the mean over all resamples is the plain cost
    S, Y, A = map(np.array, (LS, LY, LA))
    for t, plain in [(0.9, 45), (0.6, 40)]:
        mean = np.mean([cost.cost_at(Y[i], S[i], A[i], t, fee=10).total for i in _all_resamples()])
        assert mean == pytest.approx(plain)


def test_smoothed_chooser_skips_the_lucky_outlier():
    sm = cost.smoothed_best_threshold(LY, LS, LA, fee=10, n=5000, seed=0)
    assert sm.threshold == 0.9 and sm.alerts == 1 and sm.total == 45  # plain cost of the safer cut on the real rows


def test_smoothed_chooser_agrees_when_the_minimum_is_clear():
    # fee 5 on the paper table: flagging all 8 rows costs 40, next best is 65 at 5 alerts, no doubt here
    assert cost.smoothed_best_threshold(Y, SCORE, AMOUNT, fee=5, n=500).threshold == 0.10
    assert cost.smoothed_best_threshold(Y, SCORE, AMOUNT, fee=1e6, n=200).threshold == np.inf


def test_threshold_bootstrap_matches_best_threshold_on_each_resample():
    test = ([1, 0, 1, 0], [0.95, 0.85, 0.65, 0.1], [50, 0, 30, 0])
    spread = cost.threshold_bootstrap(LY, LS, LA, fee=10, n=50, seed=3, test=test)
    rng = np.random.default_rng(3)
    for b in range(50):
        idx = cost.stratified_indices(LY, rng)  # same draws in the same order
        best = cost.best_threshold(np.array(LY)[idx], np.array(LS)[idx], np.array(LA)[idx], fee=10)
        assert spread.thresholds[b] == best.threshold
        assert spread.val_alerts[b] == cost.cost_at(LY, LS, LA, best.threshold, 10).alerts
        assert spread.test_costs[b] == cost.cost_at(*test, best.threshold, 10).total
    assert set(spread.thresholds) == {0.9, 0.6}  # the cheapest cut jumps between the two dips


def test_threshold_spread_quantiles_keep_flag_nothing():
    spread = cost.ThresholdSpread(np.array([np.inf, 0.9, 0.6, 0.6]), np.array([0, 1, 4, 4]), None)
    q = spread.quantiles()
    assert q["threshold"] == [0.6, 0.6, np.inf]  # inverted cdf takes real values, inf is not turned into nan
    assert q["val_alerts"] == [0, 1, 4]  # sorted 0 1 4 4, median is the 2nd value, each column is ranked on its own
    assert "test_cost" not in q


def test_stratified_indices_keep_class_counts():
    y = np.array([1, 0, 0, 1, 0, 0, 0])
    idx = cost.stratified_indices(y, np.random.default_rng(0))
    assert len(idx) == 7 and y[idx].sum() == 2


def _toy_frame():
    import pandas as pd
    # 6 rows in time order, two scores tie at 0.80 on purpose
    return pd.DataFrame({
        "Time": [0, 3600, 7200, 10800, 14400, 18000],
        "Amount": [10.0, 250.0, 5.0, 99.0, 1.0, 40.0],
        "Class": [0, 1, 0, 1, 0, 0],
        "score": [0.30, 0.80, 0.95, 0.80, 0.10, 0.60],
    })


def test_alert_queue_sorted_by_score_ties_to_earlier_row():
    q = cost.alert_queue(_toy_frame(), threshold=0.6)
    # flagged at >= 0.6 are rows 1, 2, 3, 5; by score 2 (0.95), then 1 and 3 tie at 0.80 so 1 first, then 5 (0.60)
    assert q["row"].tolist() == [2, 1, 3, 5]
    assert q["amount"].tolist() == [5.0, 250.0, 99.0, 40.0]
    assert q["fraud"].tolist() == [False, True, True, False]
    assert q["hour"].tolist() == [2.0, 1.0, 3.0, 5.0]  # time in seconds / 3600


def test_alert_queue_length_matches_cost_at_alerts():
    f = _toy_frame()
    for t in [0.0, 0.1, 0.6, 0.8, 0.95, 0.96, np.inf]:
        q = cost.alert_queue(f, t)
        assert len(q) == cost.cost_at(f["Class"], f["score"], f["Amount"], t, fee=1).alerts
    assert len(cost.alert_queue(f, np.inf)) == 0  # flag nothing gives an empty queue


# raw openml labels are the strings '0' and '1', bool('0') is True so they used to turn every row into a fraud
STR_Y = ["0", "1", "0", "1"]
STR_SCORE = [0.9, 0.8, 0.3, 0.1]
STR_AMOUNT = [100, 50, 20, 30]


def test_string_labels_read_as_numbers():
    c = cost.cost_at(STR_Y, STR_SCORE, STR_AMOUNT, threshold=0.5, fee=5)
    assert c.alerts == 2  # rows 0 and 1
    assert c.caught_frauds == 1 and c.caught_amount == 50  # only row 1 is fraud, row 0 is a 100 dollar legit
    assert c.missed_frauds == 1 and c.missed_amount == 30  # row 3
    assert c.total == 40  # 30 missed + 2 alerts x 5, the old code said 60


def test_category_labels_match_int_labels():
    import pandas as pd
    cat = pd.Series(STR_Y, dtype="category")  # how the openml parquet stores Class
    a = cost.best_threshold(cat, STR_SCORE, STR_AMOUNT, fee=20)
    b = cost.best_threshold([0, 1, 0, 1], STR_SCORE, STR_AMOUNT, fee=20)
    assert a == b
    # by hand at fee 20: nothing 80, 0.9 gives 100, 0.8 gives 30 + 40 = 70, 0.3 gives 90, 0.1 gives 80
    assert b.threshold == 0.8 and b.total == 70  # all fraud labels would have picked 0.1 instead


@pytest.mark.parametrize("bad", [[2, 0, 0, 1], [-1, 0, 0, 1], [np.nan, 0, 0, 1], ["yes", "no", "no", "yes"]])
def test_labels_other_than_0_and_1_raise(bad):
    with pytest.raises(ValueError, match="0 or 1"):
        cost.cost_at(bad, STR_SCORE, STR_AMOUNT, 0.5, 5)
    with pytest.raises(ValueError, match="0 or 1"):
        cost.stratified_indices(bad, np.random.default_rng(0))


def test_bool_and_float_labels_still_work():
    a = cost.cost_at([False, True, False, True], STR_SCORE, STR_AMOUNT, 0.5, 5)
    b = cost.cost_at([0.0, 1.0, 0.0, 1.0], STR_SCORE, STR_AMOUNT, 0.5, 5)
    assert a == b and a.total == 40
