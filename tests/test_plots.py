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


def test_cost_figure_line_matches_hand_totals():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=5)
    chosen = cost.best_threshold(Y, SCORE, AMOUNT, fee=5).threshold
    assert chosen == 0.10  # flag all 8: 40 in fees and no missed fraud beats every other cut
    ax = plots.cost_curve_figure(curve, chosen, 0.5).axes[0]
    cost_line, default_line, chosen_line = ax.lines
    # missed fraud after each cut 360 360 340 340 40 40 40 0 plus 5 per alert
    assert list(cost_line.get_ydata()) == [365, 370, 355, 360, 65, 70, 75, 40]
    assert list(cost_line.get_xdata()) == SCORE  # flag nothing at inf is left off the axis
    assert np.allclose(default_line.get_xdata(), 0.5)
    assert np.allclose(chosen_line.get_xdata(), 0.10)


def test_cost_figure_skips_chosen_line_when_flag_nothing():
    curve = cost.cost_curve(Y, SCORE, AMOUNT, fee=5)
    ax = plots.cost_curve_figure(curve, np.inf, 0.5).axes[0]
    assert len(ax.lines) == 2  # cost line and the default cut-off only


def test_score_test_part_gives_every_model_on_the_same_rows(extract):
    y, scores = plots.score_test_part(extract)
    assert list(scores) == ["logistic", "random_forest", "xgboost"]
    assert all(len(s) == len(y) for s in scores.values())


def test_main_saves_png(tmp_path, monkeypatch):
    out = tmp_path / "pr.png"
    monkeypatch.setattr("sys.argv", ["plots", "--data", "extract", "--out", str(out)])
    plots.main()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
