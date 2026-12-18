"""docs/WORKED_EXAMPLE.md must agree with the code and with the hand sums"""

import numpy as np
import pandas as pd
import pytest

from fraud_triage.cost import best_threshold, cost_at, cost_curve
from fraud_triage.data import REPO_ROOT
from fraud_triage.evaluate import average_precision, no_skill
from fraud_triage.split import time_split

DOC = REPO_ROOT / "docs" / "WORKED_EXAMPLE.md"
FEE = 5


def tables(text: str) -> list[list[list[str]]]:
    """every markdown table in the text as rows of cells, header and dashes dropped"""
    out, cur = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip("|").split("|")])
        elif cur:
            out.append(cur[2:])  # skip header and the |---| line
            cur = []
    return out


def table_after(text: str, heading: str) -> list[list[str]]:
    return tables(text[text.index(heading):])[0]  # first table below the heading


def rows_frame(rows) -> pd.DataFrame:
    return pd.DataFrame(
        [(float(t), int(y), float(a), float(s)) for t, y, a, s in rows],
        columns=["Time", "Class", "Amount", "score"],
    )


@pytest.fixture(scope="module")
def text():
    return DOC.read_text()


@pytest.fixture(scope="module")
def split(text):
    val = rows_frame(table_after(text, "Validation rows:"))
    test = rows_frame(table_after(text, "Test rows:"))
    train = pd.DataFrame({"Time": np.arange(18.0), "Class": 0, "Amount": 1.0, "score": np.nan})  # 18 unlisted rows at time 0 to 17
    return time_split(pd.concat([train, val, test], ignore_index=True))


def parts(part):
    return part["Class"], part["score"], part["Amount"]


def test_doc_lists_six_validation_and_six_test_rows(text):
    assert len(table_after(text, "Validation rows:")) == 6
    assert len(table_after(text, "Test rows:")) == 6


def test_split_cuts_at_time_18_and_24(split):
    assert split.cut_val == 18.0  # int(30 * 0.6) = 18
    assert split.cut_test == 24.0  # int(30 * 0.8) = 24
    assert (len(split.train), len(split.val), len(split.test)) == (18, 6, 6)
    assert split.val["Time"].tolist() == [18, 19, 20, 21, 22, 23]
    assert split.test["Time"].tolist() == [24, 25, 26, 27, 28, 29]


def test_validation_curve_by_hand(split):
    curve = cost_curve(*parts(split.val), FEE)
    assert curve["alerts"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert curve["missed_amount"].tolist() == [180, 60, 60, 60, 0, 0, 0]  # 120 + 60, then the 60 fraud at 0.40 is the last one missed
    assert curve["total"].tolist() == [180, 65, 70, 75, 20, 25, 30]


def test_validation_curve_table_matches_code(text, split):
    curve = cost_curve(*parts(split.val), FEE)
    rows = table_after(text, "## Step 3")
    assert len(rows) == len(curve["threshold"])
    for i, (cut, alerts, missed, review, total) in enumerate(rows):
        t = curve["threshold"][i]
        assert cut == ("flag nothing" if np.isinf(t) else f"{t:.2f}")
        assert int(alerts) == curve["alerts"][i]
        assert float(missed) == curve["missed_amount"][i]
        assert float(review) == curve["review_cost"][i]
        assert float(total) == curve["total"][i]


def test_validation_picks_040_for_20(split):
    best = best_threshold(*parts(split.val), FEE)
    assert best.threshold == 0.40
    assert best.total == 20  # 4 alerts x 5, nothing missed
    assert cost_at(*parts(split.val), 0.5, FEE).total == 75  # 60 missed + 3 x 5


def test_test_rules_by_hand(split):
    y, s, a = parts(split.test)
    nothing = cost_at(y, s, a, np.inf, FEE)
    assert (nothing.alerts, nothing.total, nothing.precision, nothing.recall) == (0, 325, None, 0)
    half = cost_at(y, s, a, 0.5, FEE)
    assert (half.alerts, half.caught_frauds, half.total) == (2, 1, 135)  # 35 + 90 missed + 2 x 5
    assert half.precision == pytest.approx(1 / 2) and half.recall == pytest.approx(1 / 3)
    frozen = cost_at(y, s, a, 0.40, FEE)
    assert (frozen.alerts, frozen.caught_frauds, frozen.total) == (4, 2, 110)  # 90 missed + 4 x 5
    assert frozen.precision == pytest.approx(2 / 4) and frozen.recall == pytest.approx(2 / 3)
    hind = best_threshold(y, s, a, FEE)
    assert (hind.threshold, hind.alerts, hind.total) == (0.30, 5, 25)  # every fraud caught, 5 x 5
    assert hind.precision == pytest.approx(3 / 5) and hind.recall == 1


def test_test_table_matches_code(text, split):
    y, s, a = parts(split.test)
    rows = table_after(text, "## Step 4")
    assert [r[0] for r in rows] == ["flag nothing", "default cut-off", "chosen on validation", "cheapest on test (hindsight)"]
    frozen = best_threshold(*parts(split.val), FEE).threshold  # the doc must use the cut-off validation really picks
    cuts = [np.inf, 0.5, frozen, best_threshold(y, s, a, FEE).threshold]
    for row, cut in zip(rows, cuts):
        c = cost_at(y, s, a, cut, FEE)
        _, shown_cut, alerts, caught, missed, review, total, prec, rec = row
        assert shown_cut == ("none" if np.isinf(cut) else f"{cut:g}" if cut == 0.5 else f"{cut:.2f}")
        assert (int(alerts), int(caught)) == (c.alerts, c.caught_frauds)
        assert (float(missed), float(review), float(total)) == (c.missed_amount, c.review_cost, c.total)
        assert prec == ("undefined" if c.precision is None else f"{c.precision:.4f}")
        assert rec == f"{c.recall:.4f}"


def test_average_precision_by_hand(text, split):
    y, s, _ = parts(split.test)
    hand = (1 / 2 + 2 / 3 + 3 / 5) / 3  # frauds at ranks 2, 3 and 5
    assert average_precision(y, s) == pytest.approx(hand)
    assert f"{hand:.4f}" == "0.5889" and "= 0.5889" in text
    assert no_skill(y) == 0.5


def test_fee_20_tie_keeps_the_higher_cut_off(text, split):
    curve = cost_curve(*parts(split.val), 20)
    assert curve["total"].tolist() == [180, 80, 100, 120, 80, 100, 120]
    assert "180, 80, 100, 120, 80, 100, 120" in text
    best = best_threshold(*parts(split.val), 20)
    assert best.threshold == 0.92  # 0.92 and 0.40 both cost 80, fewer alerts wins
    on_test = cost_at(*parts(split.test), best.threshold, 20)
    assert (on_test.alerts, on_test.total) == (0, 325)  # no test score reaches 0.92



def test_readme_and_how_it_works_link_the_worked_example():
    assert "(docs/WORKED_EXAMPLE.md)" in (REPO_ROOT / "README.md").read_text()
    assert "(WORKED_EXAMPLE.md)" in (REPO_ROOT / "docs" / "HOW_IT_WORKS.md").read_text()  # same folder so no docs/ prefix
