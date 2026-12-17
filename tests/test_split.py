import pandas as pd
import pytest

from fraud_triage.split import rolling_windows, time_split, window_cuts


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


def _times(parts):
    return [p["Time"].tolist() for p in parts]


def test_rolling_windows_ten_rows_by_hand():
    # 10 rows, 3 windows -> 5 blocks of 2 rows, cuts at rows 2 4 6 8 so at times 2 4 6 8
    df = _df([float(i) for i in range(10)])
    assert window_cuts(df["Time"], 3).tolist() == [2, 4, 6, 8]
    w = list(rolling_windows(df, 3))
    assert len(w) == 3
    assert _times([w[0].train, w[0].val, w[0].test]) == [[0, 1], [2, 3], [4, 5]]
    assert _times([w[1].train, w[1].val, w[1].test]) == [[0, 1, 2, 3], [4, 5], [6, 7]]
    assert _times([w[2].train, w[2].val, w[2].test]) == [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9]]
    assert (w[1].cut_val, w[1].cut_test) == (4.0, 6.0)


def test_rolling_windows_uneven_rows_and_shuffled_input():
    # 11 rows, 2 windows -> 4 blocks, cut rows 11*1//4=2, 11*2//4=5, 11*3//4=8
    df = _df([7, 3, 10, 0, 5, 9, 1, 8, 2, 6, 4], [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0])
    w = list(rolling_windows(df, 2))
    assert sorted(w[0].train["Time"]) == [0, 1]
    assert sorted(w[0].val["Time"]) == [2, 3, 4]
    assert sorted(w[0].test["Time"]) == [5, 6, 7]
    assert sorted(w[1].train["Time"]) == [0, 1, 2, 3, 4]
    assert sorted(w[1].val["Time"]) == [5, 6, 7]
    assert sorted(w[1].test["Time"]) == [8, 9, 10]
    assert w[1].summary()["frauds"].tolist() == [1, 1, 1]  # frauds at times 3, 5 and 8


def test_rolling_windows_keep_ties_in_the_later_block():
    # 1 window -> 3 blocks, cut rows 10//3=3 and 20//3=6 land on times 2 and 6, the three 2s stay together
    df = _df([0, 1, 2, 2, 2, 5, 6, 7, 8, 9])
    (w,) = rolling_windows(df, 1)
    assert _times([w.train, w.val, w.test]) == [[0, 1], [2, 2, 2, 5], [6, 7, 8, 9]]


def test_rolling_windows_reject_bad_counts():
    with pytest.raises(ValueError):
        rolling_windows(_df([0, 1, 2, 3]), 0)
    with pytest.raises(ValueError):
        rolling_windows(_df([0, 0, 0, 0, 1, 1]), 2)  # 4 blocks but only 2 distinct times, fails before any loop


def _check_windows(df, n):
    w = list(rolling_windows(df, n))
    assert len(w) == n
    for s in w:
        assert s.train["Time"].max() < s.val["Time"].min()  # nothing from a later part sits before an earlier part
        assert s.val["Time"].max() < s.test["Time"].min()
    for a, b in zip(w, w[1:]):
        assert a.test["Time"].max() < b.test["Time"].min()  # test blocks march forward without overlap
        assert len(b.train) == len(a.train) + len(a.val)  # next train = this train plus this val block
        assert b.val.equals(a.test)  # this test block validates the next window
    first_test = w[0].cut_test
    assert sum(len(s.test) for s in w) == int((df["Time"] >= first_test).sum())  # tests cover every row from block 2 on
    assert len(w[0].train) + len(w[0].val) + sum(len(s.test) for s in w) == len(df)
    return w


def test_rolling_windows_on_extract_and_last_one_is_time_split(extract):
    w = _check_windows(extract, 3)
    sp = time_split(extract)
    assert (w[-1].cut_val, w[-1].cut_test) == (sp.cut_val, sp.cut_test)
    assert w[-1].test.equals(sp.test) and w[-1].train.equals(sp.train)
    _check_windows(extract, 5)


@pytest.mark.full_data
def test_full_rolling_windows(full):
    w = _check_windows(full, 3)
    sp = time_split(full)
    assert (w[-1].cut_val, w[-1].cut_test) == (sp.cut_val, sp.cut_test)  # 60 / 20 / 20 is the last window
    assert [len(s.test) for s in w] == [56_961, 56_963, 56_962]  # 284807 // 5 = 56961, tied times at the cuts move a row or two
