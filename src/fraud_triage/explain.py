"""shap values for the xgboost model, a global mean absolute shap ranking and the summary figure in docs/img"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from matplotlib import colormaps
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from fraud_triage import data, models
from fraud_triage.pipeline import REPORTS, score_parts
from fraud_triage.plots import IMG, NEUTRAL, SERIES, _clean

VALUE_CMAP = ListedColormap(colormaps["Blues"](np.linspace(0.25, 1, 256)))  # one hue light to dark, starts off white so low values still show

PCA_NOTE = ("V1 to V28 are PCA components the bank released instead of the real features, "
            "so a high rank says what the model leans on, not a business reason")


@dataclass
class ShapResult:
    values: np.ndarray  # one row per transaction, one column per feature, in log odds
    base_value: float  # model margin before any feature is known, the cover weighted mean leaf sum
    features: list[str]


def shap_values(model, X: pd.DataFrame) -> ShapResult:
    """exact tree shap for a fitted xgboost classifier, values are in the raw margin (log odds) not in probability"""
    X = X[models.MODEL_FEATURES]  # same columns and order the model was fit on
    explainer = shap.TreeExplainer(model)  # default tree_path_dependent, no background sample needed
    values = np.asarray(explainer.shap_values(X), dtype=float)
    base = float(np.ravel(explainer.expected_value)[0])  # binary model gives one base value
    return ShapResult(values=values, base_value=base, features=list(X.columns))


def raw_margin(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X[models.MODEL_FEATURES], output_margin=True)  # log odds before the sigmoid, what shap adds up to


def global_ranking(res: ShapResult) -> pd.DataFrame:
    """mean absolute shap per feature, largest first, ties keep the model column order"""
    mean_abs = np.abs(res.values).mean(axis=0)  # average push in either direction over all rows
    out = pd.DataFrame({"feature": res.features, "mean_abs_shap": mean_abs})
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()  # part of the total push, sums to 1
    out = out.sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)  # stable so ties stay put
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def summary_figure(res: ShapResult, X: pd.DataFrame, top_k: int = 10) -> Figure:
    """left mean abs shap of every feature, right each row's shap for the top features coloured by feature value"""
    rank = global_ranking(res)
    fig = Figure(figsize=(11, 7))  # plain figure like plots.py, no pyplot state
    ax_bar, ax_dot = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.3]})

    order = rank["feature"].tolist()[::-1]  # barh draws bottom up so reverse to put rank 1 on top
    ax_bar.barh(order, rank["mean_abs_shap"].to_numpy()[::-1], color=SERIES[0], height=0.7)
    ax_bar.set_xlabel("mean |SHAP| (log odds)")
    ax_bar.set_title(f"all {len(order)} features", loc="left", fontsize=10)
    ax_bar.tick_params(axis="y", labelsize=8)
    _clean(ax_bar)

    top = rank["feature"].tolist()[:top_k]
    X = X[res.features]
    rng = np.random.default_rng(0)  # jitter only, fixed so the png is the same every run
    for i, f in enumerate(top):
        j = res.features.index(f)
        x_val = X[f].to_numpy()
        pct = pd.Series(x_val).rank(pct=True).to_numpy()  # percentile of the feature value so one colour scale fits every column
        y = (top_k - 1 - i) + rng.uniform(-0.3, 0.3, len(x_val))  # rank 1 on top
        sc = ax_dot.scatter(res.values[:, j], y, c=pct, cmap=VALUE_CMAP, vmin=0, vmax=1, s=6,
                            linewidths=0, alpha=0.8, rasterized=True)
    ax_dot.axvline(0, color=NEUTRAL, lw=1)  # left of it pushes towards legit, right towards fraud
    ax_dot.set_yticks(range(top_k), top[::-1])
    ax_dot.set_xlabel("SHAP value per transaction (log odds, right = towards fraud)")
    ax_dot.set_title(f"top {top_k}, colour = feature value percentile", loc="left", fontsize=10)
    _clean(ax_dot)
    cb = fig.colorbar(sc, ax=ax_dot, fraction=0.04, pad=0.02)
    cb.set_label("feature value percentile (light low, dark high)")
    fig.text(0.01, 0.005, PCA_NOTE, fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))  # leave a strip at the bottom for the note
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img", type=Path, default=IMG / "shap_summary.png")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    df = data.load_full() if args.data == "full" else data.load_extract()
    sp, model, _, test = score_parts(df, seed=args.seed, name="xgboost")  # same fit as the benchmark xgboost
    X = test[models.MODEL_FEATURES]
    res = shap_values(model, X)
    gap = np.abs(res.values.sum(axis=1) + res.base_value - raw_margin(model, X)).max()  # additivity check on every test row
    rank = global_ranking(res)
    y = test["Class"].to_numpy()
    by_feat = pd.DataFrame(res.values, columns=res.features)
    rank["mean_shap_fraud"] = rank["feature"].map(by_feat[y == 1].mean())  # signed, which way it pushes real frauds
    rank["mean_shap_legit"] = rank["feature"].map(by_feat[y == 0].mean())  # signed, same for legit rows
    summary_figure(res, X).savefig(args.img, dpi=150)
    out = args.json or REPORTS / f"shap_global_{args.data}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "source": args.data,
        "model": "xgboost",
        "seed": args.seed,
        "rows_explained": len(X),  # the whole test part
        "frauds_explained": int(test["Class"].sum()),
        "base_value": res.base_value,
        "max_additivity_gap": float(gap),
        "ranking": rank.to_dict(orient="records"),
    }, indent=2))
    print(f"explained {len(X)} test rows, base value {res.base_value:.4f}, max |shap sum + base - margin| {gap:.2e}")
    for r in rank.itertuples():
        print(f"{r.rank:>2} {r.feature:<7} {r.mean_abs_shap:.4f} {r.share:6.1%}"
              f"  fraud {r.mean_shap_fraud:+.3f} legit {r.mean_shap_legit:+.3f}")
    print(f"saved {args.img} and {out}")


if __name__ == "__main__":
    main()
