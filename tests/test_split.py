import pandas as pd
import pytest

from fraud_triage.split import time_split


def _df(times, labels=None):
    labels = labels or [0] * len(times)
    return pd.DataFrame({"Time": times, "Class": labels, "Amount": 1.0})


def test_ten_rows_split_60_20_20_by_hand():
    df = _df([float(i) for i in range(10)], [0, 1, 0, 0, 0, 0, 1, 0, 0, 1])
    s = time_split(df)
    assert s.train["Time"].tolist() == [0, 1, 2, 3, 4, 5]  # 10 * 0.6 = row 6 is the first val row
    assert s.val["Time"].tolist() == [6, 7]
    assert s.test["Time"].tolist() == [8, 9]
    assert s.summary()["frauds"].tolist() == [1, 1, 1]


def test_ties_stay_together_in_later_part():
    # row 6 has time 5, same as rows 4 and 5, so all three go to validation
    df = _df([0, 1, 2, 3, 5, 5, 5, 7, 8, 9])
    s = time_split(df)
    assert s.train["Time"].tolist() == [0, 1, 2, 3]
    assert s.val["Time"].tolist() == [5, 5, 5, 7]
    assert s.test["Time"].tolist() == [8, 9]


def test_rejects_bad_fractions():
    with pytest.raises(ValueError):
        time_split(_df([0, 1, 2]), val_frac=0.5, test_frac=0.5)


def test_parts_are_ordered_and_complete_on_extract(extract):
    s = time_split(extract)
    assert len(s.train) + len(s.val) + len(s.test) == len(extract)
    assert s.train["Time"].max() < s.val["Time"].min()
    assert s.val["Time"].max() < s.test["Time"].min()


@pytest.mark.full_data
def test_full_split_adds_up(full):
    s = time_split(full)
    assert len(s.train) + len(s.val) + len(s.test) == 284_807
    assert s.train["Time"].max() < s.val["Time"].min() <= s.val["Time"].max() < s.test["Time"].min()
    assert sum(s.summary()["frauds"]) == 492
