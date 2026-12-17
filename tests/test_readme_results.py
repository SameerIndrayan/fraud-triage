"""the readme results tables must be the numbers in reports/benchmark.json, nothing typed by hand"""

import json

import pytest

from fraud_triage import bench
from fraud_triage.pipeline import REPORTS


@pytest.fixture(scope="module")
def saved():
    return json.loads((REPORTS / "benchmark.json").read_text())


@pytest.fixture(scope="module")
def block():
    return bench.readme_block(bench.README.read_text())


def _rows(block, header_start):
    lines = block.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(header_start))
    out = []
    for ln in lines[i + 2:]:  # skip header and rule
        if not ln.startswith("|"):
            break
        out.append([c.strip() for c in ln.strip("|").split("|")])
    return out


def _pair(cell):
    lo, hi = cell.split(" to ")
    return float(lo), float(hi)


def test_saved_benchmark_is_the_full_data_run(saved):
    assert saved["source"] == "full" and saved["rows"] == 284807  # readme quotes the real data, not the extract
    assert saved["split"][2]["frauds"] == 75


def test_readme_block_is_rendered_from_saved_benchmark(saved, block):
    assert block == bench.readme_results(saved)  # rerun bench --save --readme if this fails


def test_metrics_table_values_match_benchmark(saved, block):
    rows = _rows(block, "| model (test part)")
    assert [r[0] for r in rows] == ["logistic regression", "random forest", "XGBoost"]
    for r, m in zip(rows, saved["models"]):
        t, ci = m["test_metrics"], m["test_intervals_95"]
        assert float(r[1]) == pytest.approx(t["average_precision"], abs=5e-5)  # four decimals in the table
        assert _pair(r[2]) == pytest.approx(ci["average_precision"], abs=5e-4)  # three decimals
        assert float(r[3]) == pytest.approx(t["no_skill"], abs=5e-5)
        assert float(r[4]) == pytest.approx(t["recall_at_p90"], abs=5e-5)
        assert _pair(r[5]) == pytest.approx(ci["recall_at_p90"], abs=5e-4)
        assert float(r[6]) == pytest.approx(t["precision_at_r80"], abs=5e-5)


def test_cost_table_values_match_benchmark(saved, block):
    rows = _rows(block, "| review fee")
    xgb = next(m for m in saved["models"] if m["model"] == "xgboost")
    assert len(rows) == len(xgb["costs"]) == 3
    for r, c in zip(rows, xgb["costs"]):
        assert float(r[0]) == c["fee"]
        assert float(r[1]) == pytest.approx(c["val_threshold"], abs=5e-5)
        assert int(r[2]) == c["test_at_val_threshold"]["alerts"]
        assert r[3] == f"{c['test_at_val_threshold']['caught_frauds']}/75"
        assert float(r[4]) == pytest.approx(c["test_at_val_threshold"]["total"], abs=5e-3)
        assert float(r[5]) == pytest.approx(c["test_at_default_05"]["total"], abs=5e-3)
        assert float(r[6]) == pytest.approx(c["test_flag_nothing"]["total"], abs=5e-3)
        best, thr = r[7].rstrip(")").split(" (")
        assert float(best) == pytest.approx(c["test_hindsight_best"]["total"], abs=5e-3)
        assert float(thr) == pytest.approx(c["test_hindsight_best"]["threshold"], abs=5e-5)


def test_readme_shows_the_exact_command(block):
    text = bench.README.read_text()
    assert "python -m fraud_triage.bench --data full --save --readme" in text
