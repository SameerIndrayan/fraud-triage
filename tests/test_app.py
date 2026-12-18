import json
import re
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

from fraud_triage import data
from fraud_triage.split import time_split

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def test_app_renders_metrics_and_reacts_to_fee():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    labels = [m.label for m in at.metric][:4]  # the cost row, the budget row comes after it
    assert labels == ["threshold (from validation)", "test cost at threshold",
                      "test cost at 0.5", "test cost flagging nothing"]
    nothing_before, default_before = at.metric[3].value, at.metric[2].value
    at.sidebar.slider[0].set_value(50.0).run()
    assert not at.exception
    assert at.metric[3].value == nothing_before  # flagging nothing has no review fee so it stays put
    assert at.metric[2].value != default_before  # the 0.5 cut-off has alerts, so a dearer fee costs more


def test_app_shows_cost_curve_next_to_pr_curves():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert [h.value for h in at.subheader][:3] == ["daily alert budget on test", "XGBoost cost on test", "precision-recall on test, all models"]
    left, right = at.columns[-2:]  # the two chart columns come after the four cost and three budget metric columns
    assert [x.type for x in left.children.values()] == ["subheader", "image", "caption"]  # cost chart has a note under it
    assert [x.type for x in right.children.values()] == ["subheader", "image"]


def test_cost_chart_caption_gives_the_hindsight_best_from_cost_py():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    from fraud_triage import cost, pipeline

    full = data.RAW_PATH.exists()  # same source rule as the page
    df = data.load_full(fetch=False) if full else data.load_extract()
    _, _, _, t = pipeline.saved_parts(df) if full else pipeline.score_parts(df)  # same xgboost scores the page shows
    best = cost.best_threshold(t["Class"], t["score"], t["Amount"], 5.0)  # page default fee
    cap = list(at.columns[-2].children.values())[2].value
    assert f"hindsight best on test: {best.alerts} alerts for ${best.total:,.0f}," in cap


def _dollars(metric):
    return float(metric.value.replace("$", "").replace(",", ""))  # "$3,787.83" -> 3787.83


def _test_fraud_amount():
    df = data.load_full(fetch=False) if data.RAW_PATH.exists() else data.load_extract()  # same source rule as the page
    test = time_split(df).test
    return round(float(test.loc[test["Class"] == 1, "Amount"].sum()), 2)


def test_budget_slider_moves_the_dollars_caught_and_stays_under_total():
    total = _test_fraud_amount()
    assert total == 7729.26  # both the extract and the full file keep all 75 test frauds, so the sum is the same
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    labels = [m.label for m in at.metric][4:]
    assert labels == ["fraud $ caught, model ranking", "fraud $ caught, largest amounts", "fraud $ in test part"]
    assert at.slider(key="per_day").value == 100  # page default
    seen = []
    for n in (10, 50, 100, 500, 1000):
        at.slider(key="per_day").set_value(n).run()
        assert not at.exception
        model, amount, ceiling = (_dollars(m) for m in at.metric[4:7])
        assert ceiling == total  # the third metric is the test part's fraud amount, untouched by the slider
        assert 0 <= model <= total and 0 <= amount <= total  # neither rule can stop more fraud than there is
        gap = at.metric[4].delta
        assert float(gap.split(" ")[0].replace("$", "").replace(",", "")) == pytest.approx(model - amount, abs=0.01)
        assert f"{n} reviews a day" in at.caption[1].value
        seen.append((model, amount))
    models_, amounts = zip(*seen)
    assert list(models_) == sorted(models_) and list(amounts) == sorted(amounts)  # top n of a day sits inside top n+10, so never less caught
    assert len(set(seen)) == len(seen)  # every budget moved at least one of the two numbers
    assert models_[0] < models_[-1]


def _alerts_in_caption(at):
    cap = at.caption[0].value  # the summary line under the metrics, built from cost.cost_at
    return int(re.search(r"(\d+) alerts", cap).group(1))


def test_alert_queue_has_one_row_per_alert_sorted_by_score():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    for fee in (None, 20.0):  # default fee and a dearer one that moves the threshold
        if fee is not None:
            at.sidebar.slider[0].set_value(fee).run()
            assert not at.exception
        q = at.dataframe[0].value
        assert list(q.columns) == ["row", "hour", "amount", "score", "fraud"]
        assert len(q) == _alerts_in_caption(at)  # one table row per alert at the chosen threshold
        assert q["score"].is_monotonic_decreasing  # highest score on top
        assert q["row"].is_unique


def test_selecting_a_queue_row_draws_its_waterfall():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    n = len(at.dataframe[0].value)
    assert at.subheader[-1].value == f"why alert 1 of {n} was flagged"  # top alert shown before any pick
    pick = min(3, n - 1)
    at.session_state["queue"] = {"selection": {"rows": [pick], "columns": []}}  # what a click on the row sends
    at.run()
    assert not at.exception
    assert at.subheader[-1].value == f"why alert {pick + 1} of {n} was flagged"
    tail = [e.type for e in at.main][-3:]
    assert tail == ["dataframe", "subheader", "image"]  # the waterfall image comes right after its heading


@pytest.mark.full_data
def test_top_of_queue_is_the_case_in_the_readme(full):
    saved = json.loads((Path(APP).parents[1] / "reports" / "shap_global_full.json").read_text())
    at = AppTest.from_file(APP, default_timeout=600).run()  # reads the full file and still fits the forest and logistic on it, over 120 s on a 4 core ci runner
    assert not at.exception
    top = at.dataframe[0].value.iloc[0]
    assert int(top["row"]) == saved["top_case"]["test_row"]  # same transaction explain.py drew for docs/img/shap_case.png
    assert top["amount"] == pytest.approx(saved["top_case"]["amount"])


@pytest.mark.full_data
def test_queue_numbers_in_readme(full):
    from fraud_triage import cost, explain, pipeline

    _, model, val, test = pipeline.saved_parts(full)  # the committed seed 0 fit the page loads, a linux refit differs
    rows = {}
    for fee in (2, 5, 20):
        t = cost.best_threshold(val["Class"], val["score"], val["Amount"], fee).threshold
        q = cost.alert_queue(test, t)
        rows[fee] = (round(t, 4), len(q), int(q["fraud"].sum()))
    assert rows == {2: (0.1287, 203, 62), 5: (0.1287, 203, 62), 20: (0.9676, 62, 56)}  # the readme queue table
    q = cost.alert_queue(test, cost.best_threshold(val["Class"], val["score"], val["Amount"], 5).threshold)
    assert q["fraud"][:41].all() and not q["fraud"][41]  # first false alarm is the 42nd alert
    first_legit = q.iloc[41]
    assert first_legit["amount"] == pytest.approx(0.77)
    assert first_legit["score"] == pytest.approx(0.9972, abs=5e-5)
    case = explain.case_explanation(model, test.iloc[int(first_legit["row"])])
    assert case.top.index[:3].tolist() == ["V14", "V4", "V10"]
    assert case.top.iloc[:3].round(2).tolist() == [3.27, 1.28, 0.95]


@pytest.mark.full_data
def test_saved_xgboost_is_the_benchmark_fit(full):
    from fraud_triage import cost, pipeline

    saved = json.loads((Path(APP).parents[1] / "reports" / "benchmark.json").read_text())
    xgb = next(m for m in saved["models"] if m["model"] == "xgboost")
    _, _, val, test = pipeline.saved_parts(full)
    for c in xgb["costs"]:
        t = cost.best_threshold(val["Class"], val["score"], val["Amount"], c["fee"]).threshold
        assert t == pytest.approx(c["val_threshold"], abs=1e-6)  # same threshold the benchmark picked on validation
        on_test = cost.cost_at(test["Class"], test["score"], test["Amount"], t, c["fee"])
        assert on_test.alerts == c["test_at_val_threshold"]["alerts"]
        assert on_test.caught_frauds == c["test_at_val_threshold"]["caught_frauds"]
        assert on_test.total == pytest.approx(c["test_at_val_threshold"]["total"], abs=1e-6)


@pytest.mark.full_data
def test_budget_numbers_in_readme(full):
    from fraud_triage import capacity, pipeline

    _, _, _, test = pipeline.saved_parts(full)  # the fit the page loads on the full file
    got = {}
    for n in (10, 50, 100, 200, 500, 1000):
        r = capacity.compare(test, n)
        got[n] = tuple((r[k].caught_frauds, round(r[k].caught_amount, 2), round(100 * r[k].share_amount_caught, 1))
                       for k in ("model", "amount"))
    assert got == {  # the readme daily budget table
        10: ((10, 144.37, 1.9), (0, 0.0, 0.0)),
        50: ((47, 3787.83, 49.0), (0, 0.0, 0.0)),
        100: ((58, 5093.21, 65.9), (0, 0.0, 0.0)),
        200: ((62, 5361.17, 69.4), (0, 0.0, 0.0)),
        500: ((65, 6010.53, 77.8), (2, 2601.92, 33.7)),
        1000: ((66, 6013.67, 77.8), (3, 3598.19, 46.6)),
    }
    steps = range(10, 1001, 10)  # every slider position
    first = next(n for n in steps if capacity.budget(test, n, "amount").caught_frauds)
    assert first == 220  # the 1504.93 fraud is the 219th largest test amount


def _page_on_extract(monkeypatch, reports):
    monkeypatch.setattr(data, "RAW_PATH", reports / "no_full_file.parquet")  # force the extract so this runs the same everywhere
    monkeypatch.setenv("FRAUD_TRIAGE_REPORTS", str(reports))  # page looks for reports/app_extract here
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def test_page_loads_the_saved_artifact_and_shows_the_same_numbers(monkeypatch, tmp_path):
    from fraud_triage import artifact

    trained = _page_on_extract(monkeypatch, tmp_path / "empty")
    assert trained.sidebar.caption[0].value.startswith("models: trained (no saved artifact)")
    artifact.save(artifact.build(data.load_extract(), "extract"), tmp_path / "saved" / "app_extract")
    loaded = _page_on_extract(monkeypatch, tmp_path / "saved")
    assert loaded.sidebar.caption[0].value == "models: loaded app_extract"
    assert [m.value for m in loaded.metric] == [m.value for m in trained.metric]  # every headline number the same
    assert loaded.dataframe[0].value.equals(trained.dataframe[0].value)  # same alert queue row for row


def test_page_retrains_when_the_saved_checksum_does_not_match(monkeypatch, tmp_path):
    from fraud_triage import artifact

    folder = artifact.save(artifact.build(data.load_extract(), "extract"), tmp_path / "app_extract")
    meta = json.loads((folder / artifact.META).read_text())
    meta["data_sha256"] = "f" * 64  # as if saved from another copy of the data
    (folder / artifact.META).write_text(json.dumps(meta))
    at = _page_on_extract(monkeypatch, tmp_path)
    assert at.sidebar.caption[0].value.startswith("models: trained (data_sha256 differs)")
    assert "python -m fraud_triage.pipeline --data extract" in at.sidebar.caption[0].value


@pytest.mark.full_data
def test_gif_numbers_in_readme(full):
    from fraud_triage import cost, explain, pipeline

    _, model, val, test = pipeline.saved_parts(full)  # the fit the page loads, so the numbers the gif shows
    t = cost.best_threshold(val["Class"], val["score"], val["Amount"], 10.0).threshold  # the gif ends at a $10 fee
    assert round(t, 4) == 0.9676
    on_test = cost.cost_at(test["Class"], test["score"], test["Amount"], t, 10.0)
    assert (on_test.alerts, round(on_test.total)) == (62, 4255)
    q = cost.alert_queue(test, t)
    picked = q.iloc[9]  # the 10th row the gif clicks
    assert (int(picked["row"]), round(float(picked["amount"]), 2), bool(picked["fraud"])) == (35479, 127.14, True)
    case = explain.case_explanation(model, test.iloc[int(picked["row"])])
    assert round(case.probability, 4) == 0.9998
    assert case.top.index[:3].tolist() == ["V14", "V10", "V12"]
    assert case.top.iloc[:3].round(2).tolist() == [3.41, 1.51, 1.01]
