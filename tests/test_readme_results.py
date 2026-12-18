"""the readme results tables must be the numbers in reports/benchmark.json, nothing typed by hand"""

import json

import pytest

from fraud_triage import bench, tables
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
    assert block == tables.readme_results(saved)  # rerun bench --save --readme if this fails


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
    assert "python -m fraud_triage.bench --data full --windows 3 --save --readme" in text


def _thr_cell(cell):
    return None if cell == "flag nothing" else float(cell)


def test_threshold_study_table_values_match_benchmark(saved, block):
    rows = _rows(block, "| model | review fee | resample thresholds")
    study = [(m, s) for m in saved["models"] for s in m["threshold_study"]]
    assert len(rows) == len(study) == 9  # three models times fees 2, 5 and 20
    for r, (m, s) in zip(rows, study):
        assert r[0] == tables.LABELS[m["model"]] and float(r[1]) == s["fee"]
        for cell, want in zip(r[2].split(" / "), s["val_threshold_q"]):
            got = _thr_cell(cell)
            assert got == want if want is None else got == pytest.approx(want, abs=5e-5)
        assert [int(a) for a in r[3].split(" / ")] == s["val_alerts_q"]
        assert [float(c) for c in r[4].split(" / ")] == pytest.approx(s["test_cost_q"], abs=5e-3)
        thr, total = r[5].split(", ")
        assert _thr_cell(thr) == pytest.approx(s["single"]["threshold"], abs=5e-5)
        assert float(total) == pytest.approx(s["single"]["test"]["total"], abs=5e-3)
        left, total = r[6].split(", ")
        thr, alerts = left.rstrip(")").split(" (")
        assert _thr_cell(thr) == pytest.approx(s["smoothed"]["threshold"], abs=5e-5)
        assert int(alerts) == s["smoothed"]["val_alerts"]
        assert float(total) == pytest.approx(s["smoothed"]["test"]["total"], abs=5e-3)
        assert float(r[7]) == pytest.approx(s["test_cost_at_default_05"], abs=5e-3)


def test_window_tables_match_benchmark(saved, block):
    ws = saved["windows"]
    assert len(ws) == 3 and ws[-1]["split"] == saved["split"]  # last window is the main 60 20 20 split
    ap = _rows(block, "| window | train rows")
    assert len(ap) == 3
    for r, w in zip(ap, ws):
        assert int(r[0]) == w["window"]
        assert r[4] == f"{w['split'][2]['rows']:,} ({w['split'][2]['frauds']})"
        assert float(r[5]) == pytest.approx(w["no_skill"], abs=5e-5)
        assert [float(x) for x in r[6:]] == pytest.approx([m["average_precision"] for m in w["models"]], abs=5e-5)
    costs = _rows(block, "| window | review fee")
    want = [(w, i) for w in ws for i in range(3)]
    assert len(costs) == len(want) == 9
    for r, (w, i) in zip(costs, want):
        cs = [m["costs"][i] for m in w["models"]]
        assert int(r[0]) == w["window"] and float(r[1]) == cs[0]["fee"]
        assert float(r[2]) == pytest.approx(cs[0]["test_flag_nothing"]["total"], abs=5e-3)
        got = [float(x) for x in r[3:]]
        exp = [v for c in cs for v in (c["test_at_val_threshold"]["total"], c["test_at_default_05"]["total"])]
        assert got == pytest.approx(exp, abs=5e-3)


def test_capacity_table_matches_benchmark(saved, block):
    c = saved["capacity"]
    assert c["budgets"] == [50, 100, 200] and c["total_frauds"] == 75
    rows = _rows(block, "| alerts per day")
    assert len(rows) == len(c["results"]) == 3 * 4  # amount rule and three models per budget
    for r, want in zip(rows, c["results"]):
        assert int(r[0]) == want["per_day"] and int(r[2]) == want["alerts"] == want["per_day"]  # test part is one day
        assert r[1] == ("largest amounts" if want["rule"] == "amount" else f"{tables.LABELS[want['rule']]} score")
        assert r[3] == f"{want['caught_frauds']}/75"
        assert float(r[4].replace(",", "")) == pytest.approx(want["caught_amount"], abs=5e-3)
        assert float(r[5].rstrip("%")) == pytest.approx(100 * want["share_amount_caught"], abs=0.05)
