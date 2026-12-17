import numpy as np
import pytest

from fraud_triage import cost, plots

# 4 rows worked out by hand, sorted by score: fraud, legit, legit, fraud
Y4 = [1, 0, 0, 1]
S4 = [0.9, 0.8, 0.3, 0.1]

# same 8 row table as test_cost.py
SCORE = [0.95, 0.80, 0.70, 0.60, 0.40, 0.30, 0.20, 0.10]
Y = [1, 0, 1, 0, 1, 0, 0, 1]
AMOUNT = [100, 50, 20, 10, 300, 5, 7, 40]


def _scores(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)  # about 10 percent positives
    noisy = {name: y * k + rng.random(n) for name, k in [("logistic", 0.3), ("random_forest", 0.6), ("xgboost", 1.0)]}
    return y, noisy


def test_pr_figure_has_one_line_per_model_plus_no_skill():
    y, scores = _scores()
    ax = plots.pr_curve_figure(scores, y).axes[0]
    assert len(ax.lines) == len(scores) + 1  # three models and the no-skill line
    labels = [ln.get_label() for ln in ax.lines]
    assert labels[0].startswith("logistic regression")
    assert labels[1].startswith("random forest")
    assert labels[2].startswith("XGBoost")
    assert labels[3].startswith("no skill")


def test_no_skill_line_sits_at_the_fraud_rate():
    y, scores = _scores()
    no_skill = plots.pr_curve_figure(scores, y).axes[0].lines[-1]
    assert np.allclose(no_skill.get_ydata(), y.mean())  # flat line, both ends at the fraud rate
    assert y.mean() == pytest.approx(y.sum() / len(y))


def test_no_skill_line_hand_counted():
    ax = plots.pr_curve_figure({"xgboost": S4}, Y4).axes[0]
    assert np.allclose(ax.lines[-1].get_ydata(), 0.5)  # 2 frauds out of 4 rows


def test_pr_line_points_hand_counted():
    line = plots.pr_curve_figure({"xgboost": S4}, Y4).axes[0].lines[0]
    pts = set(zip(np.round(line.get_xdata(), 4), np.round(line.get_ydata(), 4)))
    # cut at 0.9: 1 alert 1 fraud -> recall 1/2 precision 1
    # cut at 0.8: 2 alerts 1 fraud -> recall 1/2 precision 1/2
    # cut at 0.3: 3 alerts 1 fraud -> recall 1/2 precision 1/3
    # cut at 0.1: 4 alerts 2 frauds -> recall 1 precision 1/2
    # plus the (recall 0, precision 1) start point sklearn adds
    assert pts == {(0.0, 1.0), (0.5, 1.0), (0.5, 0.5), (0.5, 0.3333), (1.0, 0.5)}
    assert line.get_drawstyle() == "steps-post"


def test_pr_legend_shows_average_precision():
    line = plots.pr_curve_figure({"xgboost": S4}, Y4).axes[0].lines[0]
    assert line.get_label() == "XGBoost (AP 0.750)"  # (1 + 1/2) / 2 frauds = 0.75


def _marked(ax):
    """legend text -> (x, y) of each marked point, empty lists for a point with zero alerts"""
    return {ln.get_label().split(":")[0]: (list(ln.get_xdata()), list(ln.get_ydata()))
            for ln in ax.lines if ln.get_linestyle() == "None"}


def test_cost_figure_line_matches_hand_totals():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=5)
    chosen = cost.best_threshold(Y, SCORE, AMOUNT, fee=5).threshold
    assert chosen == 0.10  # flag all 8: 40 in fees and no missed fraud beats every other cut
    ax = plots.cost_curve_figure(curve, chosen, 0.5).axes[0]
    cost_line, nothing_line = ax.lines[:2]
    # missed fraud after each cut 360 360 340 340 40 40 40 0 plus 5 per alert
    assert list(cost_line.get_ydata()) == [365, 370, 355, 360, 65, 70, 75, 40]
    assert list(cost_line.get_xdata()) == [1, 2, 3, 4, 5, 6, 7, 8]  # x is alerts now, flag nothing has no spot on a log axis
    assert ax.get_xscale() == "log"
    assert np.allclose(nothing_line.get_ydata(), 460)  # all four frauds missed 100 + 20 + 300 + 40, no fees
    assert nothing_line.get_label() == "flag nothing $460"


def test_marks_by_hand_at_fee_5():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=5)
    m = plots.cost_marks(curve, chosen=0.35, default=0.5)
    # 0.5 flags the 4 rows down to 0.60: misses 300 and 40, 340 + 20 = 360
    assert m["default"] == {"threshold": 0.5, "alerts": 4, "total": 360}
    # 0.35 flags the 5 rows down to 0.40: misses only 40, 40 + 25 = 65
    assert m["chosen"] == {"threshold": 0.35, "alerts": 5, "total": 65}
    # cheapest in hindsight is flag all 8: 0 missed + 40 in fees
    assert m["hindsight"] == {"threshold": 0.10, "alerts": 8, "total": 40}


def test_marks_by_hand_at_fee_50():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=50)
    m = plots.cost_marks(curve, chosen=0.95, default=0.5)
    assert (m["default"]["alerts"], m["default"]["total"]) == (4, 540)  # 340 missed + 4 x 50
    assert (m["chosen"]["alerts"], m["chosen"]["total"]) == (1, 410)  # 360 missed + 1 x 50
    assert (m["hindsight"]["threshold"], m["hindsight"]["total"]) == (0.40, 290)  # 40 missed + 5 x 50, as in test_cost


@pytest.mark.parametrize("fee", [0.5, 5, 50, 1e6])
@pytest.mark.parametrize("chosen", [np.inf, 0.95, 0.5, 0.35, 0.10, 0.01])
def test_marks_sit_at_cost_py_costs(fee, chosen):
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=fee)
    m = plots.cost_marks(curve, chosen, 0.5)
    for name, t in (("chosen", chosen), ("default", 0.5)):
        c = cost.cost_at(Y, SCORE, AMOUNT, t, fee)
        assert (m[name]["alerts"], m[name]["total"]) == (c.alerts, pytest.approx(c.total))
    best = cost.best_threshold(Y, SCORE, AMOUNT, fee)
    assert m["hindsight"] == {"threshold": best.threshold, "alerts": best.alerts, "total": pytest.approx(best.total)}


def test_figure_draws_the_marks_where_cost_marks_puts_them():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=5)
    ax = plots.cost_curve_figure(curve, 0.35, 0.5).axes[0]
    assert _marked(ax) == {"0.5 cut-off": ([4], [360]), "chosen on validation": ([5], [65]),
                           "hindsight best on test": ([8], [40])}
    labels = [ln.get_label() for ln in ax.lines]
    assert "chosen on validation: 5 alerts at 0.3500, $65" in labels  # the cut-off as picked, not the test score 0.40 it lands on


def test_flag_nothing_choice_has_no_marker_but_keeps_its_label():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=5)
    ax = plots.cost_curve_figure(curve, np.inf, 0.5).axes[0]
    assert _marked(ax)["chosen on validation"] == ([], [])  # zero alerts has no place on a log axis
    assert "chosen on validation: 0 alerts at none, $460" in [ln.get_label() for ln in ax.lines]


def test_y_window_by_hand_at_fee_50():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=50)
    ax = plots.cost_curve_figure(curve, 0.40, 0.5).axes[0]
    y0, y1 = ax.get_ylim()
    assert y1 == pytest.approx(1.15 * 540)  # dearest of flag nothing 460 and the marks (0.5 at 540), plus 15 percent
    assert y0 == pytest.approx(290 - (621 - 290) * 0.3)  # minimum 290 minus 30 percent of the gap up to the top
    x0, x1 = ax.get_xlim()
    assert (x0, x1) == pytest.approx((0.8, 8 * 1.05))  # every cut-off is under the top, so x runs to all 8 rows


def test_window_clips_flag_everything_by_hand():
    # one fraud of 101 on top, 999 legit rows below 0.5, fee 5: k alerts cost 5k once the fraud is caught
    s = [0.99] + list(np.linspace(0.4, 0.0, 999))
    y = [1] + [0] * 999
    amt = [101] + [1] * 999
    curve = cost.cost_curve(y, s, amt, fee=5)
    assert curve["total"][-1] == 5000  # flag everything, 44 times the cheapest point
    ax = plots.cost_curve_figure(curve, 0.99, 0.5).axes[0]
    assert ax.get_ylim() == pytest.approx((0, 116.15))  # top 1.15 x flag nothing 101, bottom 5 - 0.3 x 111.15 is below 0 so 0
    assert ax.get_xlim() == pytest.approx((0.8, 34.5))  # 23 alerts cost 115, the last one under the top, then 1.5 x room


def test_top_axis_labels_the_cut_off_at_each_alert_count():
    s = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.005]
    y = [1] + [0] * 11
    curve = cost.cost_curve(y, s, [10] * 12, fee=1)
    ticks, labels = plots._threshold_ticks(curve, 0.8, 12)
    assert ticks == [1, 10]
    assert labels == ["0.9000", "0.0500"]  # first and tenth highest score
    tied = cost.cost_curve([1, 0, 1], [0.5, 0.5, 0.2], [10, 0, 10], fee=1)
    assert plots._threshold_ticks(tied, 0.8, 3) == ([1], ["none"])  # a tie means no cut-off raises exactly 1 alert
    assert plots._fmt_threshold(0.99993) == "0.99993"  # near 1 one more digit


@pytest.mark.parametrize("fee", [2.0, 5.0, 20.0])
def test_figure_renders_on_extract_with_marks_at_cost_py_costs(extract, fee, tmp_path):
    from fraud_triage import pipeline

    fig, m = plots.xgboost_cost_figure(extract, "extract", fee)
    _, _, val, test = pipeline.score_parts(extract)
    yt, st, at = test["Class"], test["score"], test["Amount"]
    chosen = cost.best_threshold(val["Class"], val["score"], val["Amount"], fee)
    for name, t in (("chosen", chosen.threshold), ("default", 0.5)):
        c = cost.cost_at(yt, st, at, t, fee)
        assert (m[name]["alerts"], m[name]["total"]) == (c.alerts, pytest.approx(c.total))
    assert m["hindsight"]["total"] == pytest.approx(cost.best_threshold(yt, st, at, fee).total)
    drawn = _marked(fig.axes[0])
    for name, text in (("default", "0.5 cut-off"), ("chosen", "chosen on validation"), ("hindsight", "hindsight best on test")):
        if m[name]["alerts"]:
            assert drawn[text] == ([m[name]["alerts"]], [pytest.approx(m[name]["total"])])
    out = tmp_path / "cost.png"
    fig.savefig(out, dpi=80)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.full_data
def test_full_data_marks_match_benchmark(full):
    import json

    from fraud_triage.pipeline import REPORTS

    b = json.loads((REPORTS / "benchmark.json").read_text())
    costs = next(r for r in b["models"] if r["model"] == "xgboost")["costs"]
    for c in costs:
        _, m = plots.xgboost_cost_figure(full, "full", c["fee"])
        for name, key in (("chosen", "test_at_val_threshold"), ("default", "test_at_default_05"),
                          ("hindsight", "test_hindsight_best")):
            assert m[name]["alerts"] == c[key]["alerts"]
            assert m[name]["total"] == pytest.approx(c[key]["total"], abs=1e-6)


def test_score_test_part_gives_every_model_on_the_same_rows(extract):
    y, scores = plots.score_test_part(extract)
    assert list(scores) == ["logistic", "random_forest", "xgboost"]
    assert all(len(s) == len(y) for s in scores.values())


def test_main_saves_png(tmp_path, monkeypatch):
    out = tmp_path / "pr.png"
    cost_out = tmp_path / "cost.png"
    monkeypatch.setattr("sys.argv", ["plots", "--data", "extract", "--out", str(out), "--cost-out", str(cost_out)])
    plots.main()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert cost_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
