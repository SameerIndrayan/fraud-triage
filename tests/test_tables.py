"""the markdown tables built from a benchmark dict, checked line by line against hand worked values"""

from fraud_triage import tables


def test_threshold_label():
    assert tables._thr(None) == "flag nothing"
    assert tables._thr(0.123456) == "0.1235"


def test_readme_results_hand_checked(tiny):
    lines = tables.readme_results(tiny).splitlines()
    assert lines[0] == ("Full data, test part = last 20 percent of the timeline: 4,000 transactions, 4 frauds, "
                        "1,234.50 in fraud amount.")
    assert lines[4] == "| logistic regression | 0.7000 | 0.610 to 0.889 | 0.0013 | 0.7500 | 0.500 to 1.000 | 0.5000 |"
    assert lines[5].startswith("| XGBoost | 0.8124 |")  # 0.81236 rounds up at the fourth place
    assert "over 1,000 stratified bootstrap resamples of the test rows (seed 0)" in lines[7]
    assert lines[13] == "| 2 | 0.1235 | 10 | 3/4 | 400.00 | 600.25 | 1234.50 | 6.00 (0.9000) |"
    assert "each of 1,000 stratified resamples of the validation rows" in lines[15]
    # 0.01234 shows as 0.0123, none is flag nothing, 8.004 rounds down to 8.00
    assert lines[19] == ("| logistic regression | 2 | 0.0123 / 0.5000 / flag nothing | 0 / 40 / 400 "
                         "| 10.00 / 20.50 / 1234.50 | 0.5000, 600.25 | 0.9877 (7), 8.00 | 600.25 |")
    assert lines[20].startswith("| XGBoost | 2 |")
    assert lines[-1] == ("Timings from the same run (Linux x86_64, python 3.11.0), fitting on the 12,000 training rows: "
                         "logistic regression 1.50 s, XGBoost 1.50 s. Scoring the 4,000 test rows took 0.0123 s, "
                         "0.0123 s. The 1,000 bootstrap resamples took 10.0 s, 10.0 s; "
                         "the threshold study at three fees took 4.0 s, 4.0 s.")


def test_no_window_tables_without_windows():
    assert tables.window_tables({"models": []}) == []


def _window(k, hours, ap, val_cost, cost_05):
    part = lambda rows, frauds, t0, t1: {"rows": rows, "frauds": frauds, "time_from": t0, "time_to": t1}  # noqa: E731
    fee = {"fee": 5.0, "test_flag_nothing": {"total": 999.5}, "test_at_val_threshold": {"total": val_cost},
           "test_at_default_05": {"total": cost_05}}
    return {"window": k, "no_skill": 0.00135,
            "split": [part(1000 * k, 2 * k, 0, 1), part(500, 3, 1, 2), part(500, 4, *hours)],
            "models": [{"model": "logistic", "average_precision": ap, "costs": [fee]}]}


def test_window_tables_hand_checked():
    # 9000 seconds is 2.5 hours and 12600 is 3.5, 0.81234 shows as 0.8123 and 130.456 as 130.46
    b = {"windows": [_window(1, (9000, 12600), 0.81234, 120.0, 130.456), _window(2, (12600, 18000), 0.5, 7.0, 8.0)]}
    lines = tables.window_tables(b, lambda m: "LR")
    assert lines[0] == ("| window | train rows (frauds) | val rows (frauds) | test hours | test rows (frauds) "
                        "| no-skill | AP LR |")
    assert lines[1] == "|---|---|---|---|---|---|---|"
    assert lines[2] == "| 1 | 1,000 (2) | 500 (3) | 2.5 to 3.5 | 500 (4) | 0.0014 | 0.8123 |"
    assert lines[3] == "| 2 | 2,000 (4) | 500 (3) | 3.5 to 5.0 | 500 (4) | 0.0014 | 0.5000 |"
    assert lines[5] == "| window | review fee | cost flagging nothing | LR at val choice | LR at 0.5 |"
    assert lines[7] == "| 1 | 5 | 999.50 | 120.00 | 130.46 |"
    assert lines[8] == "| 2 | 5 | 999.50 | 7.00 | 8.00 |"


def test_capacity_table_hand_checked():
    # two budgets, amount rule and one model, 3 frauds worth 1,500.50 in total
    c = {"budgets": [1, 2], "rows_by_day": {"1": 10}, "hours": [40.25, 47.96], "total_frauds": 3,
         "total_fraud_amount": 1500.5,
         "results": [{"per_day": 1, "rule": "amount", "alerts": 1, "caught_frauds": 0, "caught_amount": 0.0,
                      "share_amount_caught": 0.0},
                     {"per_day": 1, "rule": "xgboost", "alerts": 1, "caught_frauds": 1, "caught_amount": 1000.0,
                      "share_amount_caught": 1000 / 1500.5},
                     {"per_day": 2, "rule": "amount", "alerts": 2, "caught_frauds": 1, "caught_amount": 500.5,
                      "share_amount_caught": 500.5 / 1500.5},
                     {"per_day": 2, "rule": "xgboost", "alerts": 2, "caught_frauds": 2, "caught_amount": 1500.5,
                      "share_amount_caught": 1.0}]}
    lines = tables.capacity_table({"capacity": c}, lambda m: tables.LABELS[m])
    assert lines[0] == "| alerts per day | rule | alerts | frauds caught | fraud dollars caught | share of fraud dollars |"
    assert lines[2] == "| 1 | largest amounts | 1 | 0/3 | 0.00 | 0.0% |"
    assert lines[3] == "| 1 | XGBoost score | 1 | 1/3 | 1,000.00 | 66.6% |"  # 1000 / 1500.5 = 0.66644
    assert lines[4] == "| 2 | largest amounts | 2 | 1/3 | 500.50 | 33.4% |"  # 500.5 / 1500.5 = 0.33356
    assert lines[5] == "| 2 | XGBoost score | 2 | 2/3 | 1,500.50 | 100.0% |"
    assert tables._span(c) == "lies inside one day (day 1: 10 rows), so each budget is spent once"
    two = dict(c, rows_by_day={"0": 4, "1": 1200})
    assert tables._span(two) == "covers 2 days (day 0: 4 rows, day 1: 1,200 rows), so each budget is spent once per day"
    assert tables.capacity_table({}) == []


def test_metric_cells_hand_checked(tiny):
    r = tiny["models"][0]  # logistic, ap 0.70004
    assert tables.metric_cells(r) == ["0.7000", "0.610 to 0.889", "0.0013", "0.7500", "0.500 to 1.000", "0.5000"]
    assert tables.metric_cells(tiny["models"][1])[0] == "0.8124"  # 0.81236 rounds up


def test_cost_cells_hand_checked(tiny):
    c = tiny["models"][0]["costs"][0]  # fee 2, 10 alerts catch 3 of 4 frauds for 400
    assert tables.cost_cells(c, 4) == ["0.1235", 10, "3/4", "400.00", "600.25", "1234.50", "6.00 (0.9000)"]
    nothing = dict(c, val_threshold=None)  # validation said flag nothing
    assert tables.cost_cells(nothing, 4)[0] == "flag nothing"


def test_row_and_rule():
    assert tables._row(["a", 1, 2.5]) == "| a | 1 | 2.5 |"
    assert tables._rule(3) == "|---|---|---|"
    assert tables.readme_label("xgboost") == "XGBoost"
    assert tables.readme_label("new_model") == "new_model"  # no label yet, name shown as is


def test_terminal_and_readme_cost_rows_are_the_same_cells(tiny):
    tiny.update(source="extract", rows=20000, timing_seconds={"load": 0.25, "cost_curve_test": 0.01})
    md = tables.to_markdown(tiny).splitlines()
    readme = tables.readme_results(tiny, cost_model="xgboost").splitlines()
    md_row = next(ln for ln in md if ln.startswith("| xgboost | 2 |"))
    readme_row = next(ln for ln in readme if ln.startswith("| 2 | 0.1235"))
    assert md_row == "| xgboost " + readme_row  # same cells after the model column
    md_metric = next(ln for ln in md if ln.startswith("| logistic | 0.7000"))
    readme_metric = next(ln for ln in readme if ln.startswith("| logistic regression | 0.7000"))
    assert md_metric.startswith(readme_metric.replace("| logistic regression ", "| logistic "))  # terminal adds timings
    assert md_metric.endswith("| 1.5 | 0.0123 |")


def test_tables_imports_nothing_from_the_package():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(tables))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods == {"__future__"}  # pure formatting, works on a saved json without numpy or the models
