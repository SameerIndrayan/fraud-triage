import numpy as np
import pandas as pd
import pytest

from fraud_triage import capacity

# 2 day toy table worked out on paper, budget 2 alerts a day
# day 0: the model puts both frauds on top, the two biggest amounts are legit
# day 1: two frauds share score 0.8, the earlier one (time 90000) wins the tie
TOY = pd.DataFrame({
    "Time":   [100, 200, 300, 400, 90000, 90100, 90200, 90300],
    "score":  [0.9, 0.7, 0.4, 0.1, 0.8, 0.8, 0.95, 0.05],
    "Amount": [20, 300, 500, 900, 50, 70, 10, 400],
    "Class":  [1, 1, 0, 0, 1, 1, 0, 0],
})


def test_day_from_time_in_seconds():
    assert capacity.day_of([0, 86399, 86400, 172799.5, 172800]).tolist() == [0, 0, 1, 1, 2]
    with pytest.raises(ValueError):
        capacity.day_of([-1])


def test_toy_model_rule_by_hand():
    r = capacity.budget(TOY, 2, "model")
    assert r.alerts_by_day == {0: 2, 1: 2}
    # day 0 picks 0.9 and 0.7 (frauds of 20 and 300), day 1 picks 0.95 (legit) and the earlier 0.8 (fraud of 50)
    assert r.caught_frauds == 3
    assert r.caught_amount == 370  # 20 + 300 + 50
    assert r.total_frauds == 4 and r.total_fraud_amount == 440  # 20 + 300 + 50 + 70
    assert r.share_amount_caught == pytest.approx(370 / 440)


def test_toy_amount_rule_by_hand():
    r = capacity.budget(TOY, 2, "amount")
    # day 0 picks 900 and 500, both legit, day 1 picks 400 (legit) and 70 (fraud)
    assert r.alerts == 4
    assert r.caught_frauds == 1
    assert r.caught_amount == 70
    assert r.share_amount_caught == pytest.approx(70 / 440)


def test_toy_selected_rows():
    assert np.flatnonzero(capacity.top_n_per_day(TOY["Time"], TOY["score"], 2)).tolist() == [0, 1, 4, 6]
    assert np.flatnonzero(capacity.top_n_per_day(TOY["Time"], TOY["Amount"], 2)).tolist() == [2, 3, 5, 7]


def test_compare_returns_both_rules_on_same_budget():
    out = capacity.compare(TOY, 2)
    assert list(out) == ["model", "amount"]
    assert out["model"].caught_amount - out["amount"].caught_amount == 300  # 370 - 70


# hand built table for the count rule: day 0 has 5 rows, day 1 has 1 row, day 2 has 3 rows
HAND = pd.DataFrame({
    "Time":   [10, 20, 30, 40, 50, 86500, 172800, 172900, 173000],
    "score":  [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "Amount": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "Class":  [0, 1, 0, 1, 0, 1, 0, 1, 0],
})


@pytest.mark.parametrize("n, want", [
    (0, {0: 0, 1: 0, 2: 0}),
    (1, {0: 1, 1: 1, 2: 1}),
    (2, {0: 2, 1: 1, 2: 2}),
    (3, {0: 3, 1: 1, 2: 3}),
    (4, {0: 4, 1: 1, 2: 3}),
    (10, {0: 5, 1: 1, 2: 3}),
])
@pytest.mark.parametrize("rule", ["model", "amount"])
def test_exactly_min_n_rows_that_day(n, want, rule):
    r = capacity.budget(HAND, n, rule)
    assert r.alerts_by_day == want  # min(n, 5), min(n, 1), min(n, 3)
    assert r.alerts == sum(want.values())


def test_flag_all_when_budget_covers_every_row():
    r = capacity.budget(HAND, 5, "model")
    assert r.caught_frauds == r.total_frauds == 4
    assert r.caught_amount == r.total_fraud_amount == 2 + 4 + 6 + 8


def test_score_ties_broken_by_time_then_row():
    t = pd.DataFrame({"Time": [30, 10, 20, 10], "score": [0.5, 0.5, 0.5, 0.5], "Amount": [1, 1, 1, 1],
                      "Class": [0, 0, 0, 0]})
    # all scores equal, so earliest time first: time 10 twice (rows 1 and 3, row 1 wins), then time 20
    assert np.flatnonzero(capacity.top_n_per_day(t["Time"], t["score"], 1)).tolist() == [1]
    assert np.flatnonzero(capacity.top_n_per_day(t["Time"], t["score"], 2)).tolist() == [1, 3]
    assert np.flatnonzero(capacity.top_n_per_day(t["Time"], t["score"], 3)).tolist() == [1, 2, 3]


def test_pick_does_not_depend_on_row_order_when_times_differ():
    rng = np.random.default_rng(0)
    base = capacity.top_n_per_day(TOY["Time"], TOY["score"], 2)
    picked = set(TOY["Time"][base])
    for _ in range(20):
        p = rng.permutation(len(TOY))
        shuffled = TOY.iloc[p].reset_index(drop=True)
        mask = capacity.top_n_per_day(shuffled["Time"], shuffled["score"], 2)
        assert set(shuffled["Time"][mask]) == picked  # same rows, tie at 0.8 still goes to time 90000


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        capacity.top_n_per_day([1, 2], [0.1, 0.2], -1)
    with pytest.raises(ValueError):
        capacity.top_n_per_day([1, 2], [0.1, 0.2], 1.5)
    with pytest.raises(ValueError):
        capacity.top_n_per_day([1, 2], [0.1, np.nan], 1)
    with pytest.raises(ValueError):
        capacity.budget(TOY, 2, "random")
    with pytest.raises(KeyError):
        capacity.budget(TOY.drop(columns="score"), 2)


def test_compare_table_rows_and_json():
    tab = capacity.compare_table(TOY, budgets=(1, 2))
    assert tab[["per_day", "rule"]].values.tolist() == [[1, "model"], [1, "amount"], [2, "model"], [2, "amount"]]
    # n = 1: model takes 0.9 (fraud 20) and 0.95 (legit), amount takes 900 and 400 (both legit)
    assert tab["caught_amount"].tolist() == [20, 0, 370, 70]
    d = capacity.budget(TOY, 2).to_dict()
    assert d["alerts_by_day"] == {"0": 2, "1": 2} and d["share_amount_caught"] == pytest.approx(370 / 440)


def test_budget_report_on_toy_by_hand():
    rep = capacity.budget_report(TOY, {"m": TOY["score"].to_numpy()}, budgets=(1, 2))
    assert rep["budgets"] == [1, 2]
    assert rep["rows_by_day"] == {"0": 4, "1": 4}
    assert rep["hours"] == pytest.approx([100 / 3600, 90300 / 3600])
    assert rep["total_frauds"] == 4 and rep["total_fraud_amount"] == 440
    got = [(r["per_day"], r["rule"], r["alerts"], r["caught_frauds"], r["caught_amount"]) for r in rep["results"]]
    # n = 1: amount takes 900 and 400 (legit), model takes 0.9 (fraud 20) and 0.95 (legit)
    # n = 2: amount catches only the 70, model catches 20 + 300 + 50
    assert got == [(1, "amount", 2, 0, 0), (1, "m", 2, 1, 20), (2, "amount", 4, 1, 70), (2, "m", 4, 3, 370)]
    assert rep["results"][3]["share_amount_caught"] == pytest.approx(370 / 440)
    assert "_score" not in TOY.columns  # the input frame is left alone


def test_extract_with_real_scores_respects_budget(extract):
    from fraud_triage.pipeline import score_parts
    _, _, _, test = score_parts(extract)
    days = capacity.day_of(test["Time"])
    rows_per_day = pd.Series(days).value_counts().to_dict()
    for n in (5, 50):
        for r in capacity.compare(test, n).values():
            assert r.alerts_by_day == {d: min(n, c) for d, c in rows_per_day.items()}
            assert 0 <= r.caught_amount <= r.total_fraud_amount


@pytest.mark.full_data
def test_full_data_days_and_test_part_inside_day_1(full):
    from fraud_triage.split import time_split
    days, counts = np.unique(capacity.day_of(full["Time"]), return_counts=True)
    assert days.tolist() == [0, 1] and counts.tolist() == [144786, 140021]  # two days, last Time is 172792
    assert set(capacity.day_of(time_split(full).test["Time"])) == {1}  # whole test part is one partial day


@pytest.mark.parametrize("n, model, amount", [
    (1, 20, 0),      # model: row 0 (20) and row 6 (legit), amount: 900 and 400 both legit
    (2, 370, 70),    # the two worked out above
    (3, 440, 420),   # model adds row 2 (legit) and row 5 (70), amount adds 300 on day 0 and 50 on day 1
    (4, 440, 440),   # every row of both days is reviewed
])
def test_toy_budget_sweep_by_hand(n, model, amount):
    out = capacity.compare(TOY, n)
    assert out["model"].caught_amount == model
    assert out["amount"].caught_amount == amount
    assert out["model"].caught_amount <= out["model"].total_fraud_amount == 440  # never more than all the fraud


def test_string_labels_from_raw_openml_are_not_all_fraud():
    raw = TOY.assign(Class=TOY["Class"].astype(str).astype("category"))  # '0' and '1' like the parquet file
    r = capacity.budget(raw, 2, "model")
    assert r.total_frauds == 4 and r.total_fraud_amount == 440  # same as the int table, the old code said 8 and 2250
    assert r.caught_amount == 370
    rep = capacity.budget_report(raw, {"m": TOY["score"]}, budgets=(2,))
    assert rep["total_frauds"] == 4


def test_bad_label_raises_in_budget():
    with pytest.raises(ValueError, match="0 or 1"):
        capacity.budget(TOY.assign(Class=[1, 2, 0, 0, 1, 1, 0, 0]), 2, "model")
