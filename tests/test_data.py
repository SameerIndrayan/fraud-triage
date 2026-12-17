import numpy as np
import pandas as pd
import pytest

from fraud_triage import data


def _frame(n_rows, n_fraud):
    df = pd.DataFrame(np.zeros((n_rows, len(data.FEATURES))), columns=data.FEATURES)
    df["Time"] = np.arange(n_rows, dtype=float)
    df["Class"] = 0
    df.loc[: n_fraud - 1, "Class"] = 1
    return df


def test_validate_accepts_expected_counts():
    data.validate(_frame(10, 2), rows=10, fraud=2)


def test_validate_rejects_wrong_row_count():
    with pytest.raises(ValueError, match="expected 11 rows"):
        data.validate(_frame(10, 2), rows=11, fraud=2)


def test_validate_rejects_wrong_fraud_count():
    with pytest.raises(ValueError, match="expected 3 frauds"):
        data.validate(_frame(10, 2), rows=10, fraud=3)


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError, match="Amount"):
        data.validate(_frame(10, 2).drop(columns="Amount"), rows=10, fraud=2)


def test_validate_rejects_nan():
    df = _frame(10, 2)
    df.loc[3, "V5"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        data.validate(df, rows=10, fraud=2)


def test_tidy_turns_category_label_into_int_and_sorts_by_time():
    df = _frame(4, 1)
    df["Time"] = [3.0, 1.0, 2.0, 0.0]
    df["Class"] = pd.Categorical(["1", "0", "0", "0"])
    out = data.tidy(df)
    assert out["Time"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert out["Class"].dtype == np.int8
    assert out["Class"].tolist() == [0, 0, 0, 1]  # the fraud row had time 3 so it moves last


@pytest.mark.full_data
def test_full_dataset_counts(full):
    assert len(full) == 284_807
    assert int(full["Class"].sum()) == 492


def test_extract_keeps_every_fraud(extract):
    assert len(extract) == 6041
    assert int(extract["Class"].sum()) == 492
    assert extract["Time"].is_monotonic_increasing


def test_make_extract_keeps_all_frauds_and_samples_legit():
    df = _frame(1000, 10)
    ex = data.make_extract(df, legit_frac=0.1, seed=0)
    assert int(ex["Class"].sum()) == 10
    assert 10 + 50 < len(ex) < 10 + 150  # about 99 legit rows expected out of 990


@pytest.mark.full_data
def test_extract_rows_match_full_file(full, extract):
    merged = extract.merge(full, on=data.FEATURES + ["Class"], how="left", indicator=True)
    assert (merged["_merge"] == "both").all()  # every committed row is a real row from the source
