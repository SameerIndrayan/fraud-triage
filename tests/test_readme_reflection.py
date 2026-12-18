"""the what i learned and next steps sections may only quote numbers from reports/benchmark.json"""

import json
import re

import pytest

from fraud_triage.data import REPO_ROOT
from fraud_triage.pipeline import REPORTS
from test_precision_recall_doc import doc_numbers, unbacked  # same number checker as the precision recall note

README = REPO_ROOT / "README.md"
REQUIRED = ["Problem", "Approach", "Architecture", "Results", "How to run", "Limitations", "What I learned", "Next steps"]
LINK_TARGET = re.compile(r"\]\([^)]*\)")  # ](docs/x.md#14-...) anchors are not quoted numbers


def h2(text: str) -> list[str]:
    return [ln[3:].strip() for ln in text.splitlines() if ln.startswith("## ")]  # ### lines do not start with "## "


def section(text: str, name: str) -> str:
    lines = text.splitlines()
    i = lines.index(f"## {name}")
    body = []
    for ln in lines[i + 1:]:
        if ln.startswith("## "):  # next top level heading ends it
            break
        body.append(ln)
    return "\n".join(body)


def quoted(text: str) -> str:
    return LINK_TARGET.sub("]", text)


@pytest.fixture(scope="module")
def text():
    return README.read_text()


@pytest.fixture(scope="module")
def saved():
    return json.loads((REPORTS / "benchmark.json").read_text())


def test_helpers_by_hand():
    md = "# t\n\n## A\none 1\n### sub\ntwo 2\n## B\nthree 3\n"
    assert h2(md) == ["A", "B"]  # the ### heading is not a section
    assert section(md, "A") == "one 1\n### sub\ntwo 2"  # sub heading stays inside
    assert section(md, "B") == "three 3"
    assert quoted("see [x](d.md#14-why) and 0.5") == "see [x] and 0.5"


def test_required_headings_in_order(text):
    found = h2(text)
    for name in REQUIRED:
        assert name in found, name
    assert [n for n in found if n in REQUIRED] == REQUIRED  # learned and next steps come last after limitations


@pytest.mark.parametrize("name", ["What I learned", "Next steps"])
def test_sections_quote_only_benchmark_numbers(text, saved, name):
    assert saved["source"] == "full"  # readme numbers are from the full data run
    body = quoted(section(text, name))
    assert len(doc_numbers(body)) >= 10  # guard against a section losing its numbers and passing empty
    assert unbacked(body, saved) == []


def test_checker_rejects_a_number_not_in_the_file(saved):
    assert unbacked("average precision 0.806 against 0.0013", saved) == []
    assert unbacked("cost 3,384.09 with 1,519 alerts and 76 test frauds", saved) == ["3,384.09", "1,519", "76"]  # each one off by one from the run


def test_key_claims_match_the_file(saved):
    m = {x["model"]: x for x in saved["models"]}
    xgb = next(c for c in m["xgboost"]["costs"] if c["fee"] == 2.0)
    assert xgb["test_at_val_threshold"]["total"] < xgb["test_at_default_05"]["total"]  # won at a fee of 2
    xgb5 = next(c for c in m["xgboost"]["costs"] if c["fee"] == 5.0)
    assert xgb5["test_at_val_threshold"]["total"] > xgb5["test_at_default_05"]["total"]  # lost at a fee of 5
    rf, xg = m["random_forest"]["test_intervals_95"]["average_precision"], m["xgboost"]["test_intervals_95"]["average_precision"]
    assert rf[0] < xg[1] and xg[0] < rf[1]  # intervals overlap so the forest is not shown better
    assert saved["windows"][0]["models"][0]["average_precision"] < saved["windows"][2]["models"][0]["average_precision"]  # logistic rose over windows
    amount_rule = [r for r in saved["capacity"]["results"] if r["rule"] == "amount"]
    assert {r["per_day"] for r in amount_rule} == {50, 100, 200}
    assert all(r["caught_frauds"] == 0 for r in amount_rule)  # no fraud in the 200 largest test amounts
