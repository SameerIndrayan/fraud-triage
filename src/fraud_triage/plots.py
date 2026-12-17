"""figures shared by the streamlit page and the saved pngs in docs/img"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from fraud_triage import data, evaluate, models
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


def cost_curve_figure(curve: dict, chosen: float, default: float = 0.5) -> Figure:
    """total cost against threshold with the validation pick and the default cut-off marked"""
    fig = Figure(figsize=(6, 4.5))
    ax = fig.add_subplot()
    finite = np.isfinite(curve["threshold"])  # flag nothing sits at inf and cannot go on the axis
    ax.plot(curve["threshold"][finite], curve["total"][finite], color=SERIES[0], lw=1.5, label="test cost")
    ax.axvline(default, color=NEUTRAL, ls="--", lw=1, label=f"default {default:g}")
    if np.isfinite(chosen):  # when validation says flag nothing there is no line to draw
        ax.axvline(chosen, color=HIGHLIGHT, lw=1.5, label="chosen on validation")
    ax.set_xscale("logit")  # spreads out the crowded region near 0 and 1
    ax.set_xlabel("alert threshold (logit scale)")
    ax.set_ylabel("total cost ($)")
    ax.legend(frameon=False)
    _clean(ax)
    fig.tight_layout()
    return fig


def score_test_part(df, seed: int = 0, names=tuple(models.BUILDERS)):
    """train every model on the same split and return the test labels and a dict of test scores"""
    sp = time_split(df)
    scores = {}
    for name in names:
        model = models.fit(models.build(name, sp.train["Class"], seed=seed), sp.train)
        scores[name] = models.score(model, sp.test)
    return sp.test["Class"].to_numpy(), scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--out", type=Path, default=IMG / "pr_curves.png")
    args = ap.parse_args()
    df = data.load_full() if args.data == "full" else data.load_extract()
    y, scores = score_test_part(df)
    pr_curve_figure(scores, y).savefig(args.out, dpi=150)
    for name, s in scores.items():
        print(f"{name}: test average precision {evaluate.average_precision(y, s):.4f}")
    print(f"no skill {evaluate.no_skill(y):.4f}, saved {args.out}")


if __name__ == "__main__":
    main()
