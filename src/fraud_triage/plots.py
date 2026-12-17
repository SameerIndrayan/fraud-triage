"""figures shared by the streamlit page and the saved pngs in docs/img"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from fraud_triage import cost, data, evaluate, models
from fraud_triage.split import time_split

LABELS = {"logistic": "logistic regression", "random_forest": "random forest", "xgboost": "XGBoost"}
SERIES = ["#257de0", "#f47230", "#00b894"]  # fixed order so a model keeps its colour on every chart
NEUTRAL = "#888888"  # no-skill line and the 0.5 cut-off, reference marks not data
HIGHLIGHT = "#ec4647"  # the threshold picked on validation
IMG = data.REPO_ROOT / "docs" / "img"


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6)  # light grid so it stays behind the curves
    ax.set_axisbelow(True)


def pr_curve_figure(models_scores: dict, y) -> Figure:
    """one precision-recall step line per model plus a flat no-skill line at the fraud rate"""
    y = np.asarray(y)
    fig = Figure(figsize=(6, 4.5))  # plain figure, not pyplot, so nothing piles up in global state
    ax = fig.add_subplot()
    for i, (name, score) in enumerate(models_scores.items()):
        p, r, _ = precision_recall_curve(y, score)
        ap = evaluate.average_precision(y, score)
        ax.plot(r, p, drawstyle="steps-post", lw=1.5, color=SERIES[i % len(SERIES)],
                label=f"{LABELS.get(name, name)} (AP {ap:.3f})")  # step line since precision jumps at each fraud
    rate = evaluate.no_skill(y)
    ax.axhline(rate, color=NEUTRAL, ls="--", lw=1, label=f"no skill (fraud rate {rate:.4f})")  # random ranking gets this precision at any recall
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall (share of frauds flagged)")
    ax.set_ylabel("precision (share of alerts that are fraud)")
    ax.legend(frameon=False, loc="lower left")
    _clean(ax)
    fig.tight_layout()
    return fig


def curve_index(curve: dict, threshold: float) -> int:
    """curve point a threshold lands on: the lowest cut-off still at or above it, so the same alerts as cost.cost_at"""
    thr = np.asarray(curve["threshold"], dtype=float)
    return int(np.searchsorted(-thr, -threshold, side="right")) - 1  # thresholds run high to low, flip to search


def cost_marks(curve: dict, chosen: float, default: float = 0.5) -> dict:
    """the three points the chart marks: 0.5 cut-off, validation choice and the cheapest test point in hindsight"""
    picks = {
        "default": curve_index(curve, default),
        "chosen": curve_index(curve, chosen),
        "hindsight": cost._first_min(curve["total"]),  # same tie rule as cost.best_threshold, fewer alerts wins
    }
    given = {"default": default, "chosen": chosen, "hindsight": curve["threshold"][picks["hindsight"]]}
    return {name: {"threshold": float(given[name]),  # the cut-off as picked, not the test score it lands on
                   "alerts": int(curve["alerts"][i]), "total": float(curve["total"][i])} for name, i in picks.items()}


def cost_window(curve: dict, marks: dict, pad: float = 1.15) -> tuple[tuple, tuple]:
    """x and y limits: y from a bit under the minimum to a bit over flagging nothing (or a dearer marked point), x covers the curve below that"""
    alerts, total = np.asarray(curve["alerts"]), np.asarray(curve["total"], dtype=float)
    nothing = float(total[0])  # first point is flag nothing, any cut-off dearer than it is not worth drawing
    top = pad * max([nothing] + [m["total"] for m in marks.values()])
    inside = (alerts > 0) & (total <= top)  # zero alerts has no place on a log axis
    right = alerts[inside].max() if inside.any() else max(int(alerts[-1]), 1)
    right = max([right] + [m["alerts"] for m in marks.values()])  # never cut off a marked point
    low = float(total.min())  # the minimum is the hindsight best, the region around it is what matters
    bottom = max(0.0, low - (top - low) * (pad - 1) * 2)  # some room under the dip, never below zero
    return (0.8, min(1.5 * right, float(alerts[-1]) * 1.05)), (bottom, top)


def _threshold_ticks(curve: dict, lo: float, hi: float) -> tuple[list, list]:
    """top axis: at 1, 10, 100 ... alerts write the cut-off that raises that many"""
    ticks = [10 ** k for k in range(0, 7) if lo <= 10 ** k <= hi]  # same spots as the bottom axis ticks
    labels = []
    for k in ticks:
        i = int(np.searchsorted(curve["alerts"], k, side="right")) - 1  # last cut-off with at most k alerts, ties can skip k
        labels.append(_fmt_threshold(curve["threshold"][i]))
    return ticks, labels


def _fmt_threshold(t: float) -> str:
    if not np.isfinite(t):
        return "none"  # flag nothing
    return f"{t:.5f}" if t >= 0.999 else f"{t:.4f}"  # the top alerts all score 0.9999 something, one more digit tells them apart


MARKS = {  # name -> legend text, colour, marker; marker shape tells them apart without colour
    "default": ("0.5 cut-off", NEUTRAL, "s"),
    "chosen": ("chosen on validation", HIGHLIGHT, "o"),
    "hindsight": ("hindsight best on test", "#333333", "D"),
}


def cost_curve_figure(curve: dict, chosen: float, default: float = 0.5) -> Figure:
    """total cost against number of alerts (log x), cut-off on the top axis, y clipped to the useful region"""
    marks = cost_marks(curve, chosen, default)
    alerts, total = np.asarray(curve["alerts"]), np.asarray(curve["total"], dtype=float)
    fig = Figure(figsize=(6, 5.5))  # taller than the pr chart to fit the legend underneath
    ax = fig.add_subplot()
    some = alerts > 0  # flag nothing goes in as the flat reference line instead
    ax.plot(alerts[some], total[some], color=SERIES[0], lw=1.5, label="test cost")
    ax.axhline(total[0], color=NEUTRAL, ls=":", lw=1, label=f"flag nothing ${total[0]:,.0f}")
    for name, (text, colour, marker) in MARKS.items():
        m = marks[name]
        label = f"{text}: {m['alerts']:,} alerts at {_fmt_threshold(m['threshold'])}, ${m['total']:,.0f}"
        xs, ys = ([m["alerts"]], [m["total"]]) if m["alerts"] > 0 else ([], [])  # zero alerts sits on the flag nothing line
        ax.plot(xs, ys, ls="none", marker=marker, ms=8, color=colour, mec="white", mew=1.5,
                label=label, zorder=3)  # white ring keeps a marker readable on top of the line
    (x0, x1), (y0, y1) = cost_window(curve, marks)
    ax.set_xscale("log")  # alerts run from 1 to tens of thousands, the cheap region is the first few hundred
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)  # flag everything costs fee x rows and would squash the dip into a flat line
    ax.set_xlabel("alerts on test (log scale)")
    ax.set_ylabel("total cost ($)")
    top = ax.secondary_xaxis("top")  # same positions, labelled with the cut-off instead
    ticks, labels = _threshold_ticks(curve, x0, x1)
    top.set_xticks(ticks, labels, fontsize=7)
    top.set_xlabel("score cut-off at that many alerts", fontsize=8)
    _clean(ax)
    fig.tight_layout(rect=(0, 0.18, 1, 1))  # bottom strip left free for the legend
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center",
               ncol=1)  # under the plot so it never sits on the curve
    return fig


def score_test_part(df, seed: int = 0, names=tuple(models.BUILDERS)):
    """train every model on the same split and return the test labels and a dict of test scores"""
    sp = time_split(df)
    scores = {}
    for name in names:
        model = models.fit(models.build(name, sp.train["Class"], seed=seed), sp.train)
        scores[name] = models.score(model, sp.test)
    return sp.test["Class"].to_numpy(), scores


def xgboost_cost_figure(df, source: str, fee: float = 5.0) -> tuple[Figure, dict]:
    """the app's cost chart for one fee: xgboost test curve, threshold picked on validation"""
    from fraud_triage import pipeline  # late import, pipeline is heavier and only needed here

    use_saved = source == "full" and pipeline.XGB_FULL.exists()  # committed fit so the png matches the readme on any os
    _, _, val, test = pipeline.saved_parts(df) if use_saved else pipeline.score_parts(df)
    chosen = cost.best_threshold(val["Class"], val["score"], val["Amount"], fee).threshold  # validation only
    curve = cost.cost_curve(test["Class"], test["score"], test["Amount"], fee)
    return cost_curve_figure(curve, chosen, 0.5), cost_marks(curve, chosen, 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--out", type=Path, default=IMG / "pr_curves.png")
    ap.add_argument("--cost-out", type=Path, default=IMG / "cost_curve.png")
    ap.add_argument("--fee", type=float, default=5.0, help="review fee for the cost chart")
    args = ap.parse_args()
    df = data.load_full() if args.data == "full" else data.load_extract()
    y, scores = score_test_part(df)
    pr_curve_figure(scores, y).savefig(args.out, dpi=150)
    for name, s in scores.items():
        print(f"{name}: test average precision {evaluate.average_precision(y, s):.4f}")
    print(f"no skill {evaluate.no_skill(y):.4f}, saved {args.out}")
    fig, marks = xgboost_cost_figure(df, args.data, args.fee)
    fig.savefig(args.cost_out, dpi=150)
    for name, m in marks.items():
        print(f"xgboost fee {args.fee:g} {name}: threshold {m['threshold']:.4f}, {m['alerts']} alerts, test cost {m['total']:.2f}")
    print(f"saved {args.cost_out}")


if __name__ == "__main__":
    main()
