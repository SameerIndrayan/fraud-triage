"""docs/PRECISION_RECALL.md may only quote numbers that are in reports/benchmark.json"""

import json
import re

import pytest

from fraud_triage.data import REPO_ROOT
from fraud_triage.pipeline import REPORTS

DOC = REPO_ROOT / "docs" / "PRECISION_RECALL.md"
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w])")  # 1,000 and 0.6304 yes, v14 and p90 no


def benchmark_numbers(b) -> tuple[list[float], set[int]]:
    """every numeric value in the file, plus the settings written into key names like recall_at_p90"""
    values, key_ints = [], set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                key_ints.update(int(d) for d in re.findall(r"\d+", k))  # p90 r80 intervals_95 default_05
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            values.append(float(o))

    walk(b)
    return values, key_ints


def doc_numbers(text: str) -> list[tuple[str, bool]]:
    """each number token in the text and whether the word percent follows it"""
    out = []
    for m in NUM.finditer(text):
        after = text[m.end(): m.end() + 8]
        out.append((m.group(0), after.startswith(" percent")))
    return out


def is_backed(token: str, percent: bool, values: list[float], key_ints: set[int]) -> bool:
    x = float(token.replace(",", ""))
    places = len(token.split(".")[1]) if "." in token else 0
    half = 0.5 * 10 ** -places + 1e-9  # the doc value must be the file value rounded to the shown places
    if any(abs(v - x) <= half for v in values):
        return True
    if percent and (x in key_ints or any(abs(100 * v - x) <= half for v in values)):
        return True  # 90 percent precision is the p90 in recall_at_p90
    return False


def unbacked(text: str, b: dict) -> list[str]:
    values, key_ints = benchmark_numbers(b)
    return [t for t, pct in doc_numbers(text) if not is_backed(t, pct, values, key_ints)]


@pytest.fixture(scope="module")
def saved():
    return json.loads((REPORTS / "benchmark.json").read_text())


@pytest.fixture(scope="module")
def text():
    return DOC.read_text()


def test_tokenizer_by_hand():
    got = doc_numbers("cut 0.5, 1,000 resamples, 90 percent of v14 and p90 at 2636.05.")
    assert got == [("0.5", False), ("1,000", False), ("90", True), ("2636.05", False)]  # v14 and p90 skipped


def test_checker_catches_a_made_up_number():
    b = {"recall_at_p90": 0.7466666666666667, "alerts": 92}
    assert unbacked("recall 0.7467 at 90 percent precision with 92 alerts", b) == []
    assert unbacked("recall 0.7466 with 93 alerts", b) == ["0.7466", "93"]  # 0.7466 is a wrong rounding
    assert unbacked("recall 0.75 at 0.9", b) == ["0.9"]  # 0.75 is a fair rounding, 0.9 has no source
    assert unbacked("74.67 percent", b) == []  # a share written as percent is the value times 100


def test_every_number_in_the_doc_is_in_the_benchmark(saved, text):
    assert saved["source"] == "full"  # the doc quotes the full data run
    assert len(doc_numbers(text)) > 100  # guard against the doc losing its numbers and passing empty
    assert unbacked(text, saved) == []


def _table(text, header_start):
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(header_start))
    rows = []
    for ln in lines[i + 2:]:  # skip header and rule
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip("|").split("|")])
    return rows


def test_worked_example_rows_are_the_xgboost_fee_5_rows(saved, text):
    xgb = next(m for m in saved["models"] if m["model"] == "xgboost")
    c = next(c for c in xgb["costs"] if c["fee"] == 5.0)
    rows = _table(text, "| rule | cut-off")
    keys = ["test_at_default_05", "test_at_val_threshold", "test_hindsight_best", "test_flag_nothing"]
    assert len(rows) == len(keys)
    for r, k in zip(rows, keys):
        e = c[k]
        if e["threshold"] is None:
            assert r[1] == "none" and r[5] == "undefined" and e["precision"] is None
        else:
            assert float(r[1]) == pytest.approx(e["threshold"], abs=5e-5)
            assert float(r[5]) == pytest.approx(e["precision"], abs=5e-5)
        assert int(r[2]) == e["alerts"]
        assert int(r[3]) == e["caught_frauds"] and int(r[4]) == e["missed_frauds"]
        assert float(r[6]) == pytest.approx(e["recall"], abs=5e-5)
        assert float(r[7]) == pytest.approx(e["missed_amount"], abs=5e-3)
        assert float(r[8]) == pytest.approx(e["review_cost"], abs=5e-3)
        assert float(r[9]) == pytest.approx(e["total"], abs=5e-3)


def test_worked_example_arithmetic_by_hand(text):
    assert "58 / 92 = 0.6304" in text and 58 / 92 == pytest.approx(0.6304, abs=5e-5)
    assert "58 / 75 = 0.7733" in text and 58 / 75 == pytest.approx(0.7733, abs=5e-5)
    assert 92 * 5 == 460 and 2636.05 + 460 == pytest.approx(3096.05)  # missed amount plus fees


def test_model_table_matches_benchmark(saved, text):
    rows = _table(text, "| model (test part)")
    assert [r[0] for r in rows] == ["logistic regression", "random forest", "XGBoost"]
    for r, m in zip(rows, saved["models"]):
        t, ci = m["test_metrics"], m["test_intervals_95"]
        assert float(r[1]) == pytest.approx(t["average_precision"], abs=5e-5)
        lo, hi = (float(x) for x in r[2].split(" to "))
        assert (lo, hi) == pytest.approx(ci["average_precision"], abs=5e-4)
        assert float(r[3]) == pytest.approx(t["recall_at_p90"], abs=5e-5)
        assert float(r[4]) == pytest.approx(t["precision_at_r80"], abs=5e-5)
