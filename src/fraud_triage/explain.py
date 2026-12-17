"""shap values for the xgboost model, a global mean absolute shap ranking, a per case waterfall and the figures in docs/img"""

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
from fraud_triage.plots import HIGHLIGHT, IMG, NEUTRAL, SERIES, _clean

VALUE_CMAP = ListedColormap(colormaps["Blues"](np.linspace(0.25, 1, 256)))  # one hue light to dark, starts off white so low values still show

PCA_NOTE = ("V1 to V28 are PCA components the bank released instead of the real features, "
            "so a high rank says what the model leans on, not a business reason")
CASE_NOTE = ("V1 to V28 are PCA components without business meaning: a bar shows what pushed this score, "
             "not a reason an analyst can check")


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


@dataclass
class CaseExplanation:
    base_value: float  # log odds before any feature is known
    raw_score: float  # base plus every contribution, the model margin for this row
    contributions: pd.Series  # all 29 features, largest absolute first
    top: pd.Series  # the top_k of those
    rest: float  # summed contribution of the features not in top, keeps the waterfall adding up
    note: str = CASE_NOTE  # fixed text drawn under every waterfall

    @property
    def probability(self) -> float:
        return float(1 / (1 + np.exp(-self.raw_score)))  # same sigmoid the model puts on the margin

    @property
    def up(self) -> pd.Series:
        return self.top[self.top > 0]  # top features pushing towards fraud, biggest first

    @property
    def down(self) -> pd.Series:
        return self.top[self.top < 0]  # top features pushing towards legit, biggest pull first


def case_from_values(values, base_value: float, features: list[str], top_k: int = 8) -> CaseExplanation:
    """sort one row of shap values by absolute size, ties keep the model column order"""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    contrib = pd.Series(np.asarray(values, dtype=float), index=features)
    order = np.argsort(-np.abs(contrib.to_numpy()), kind="stable")  # stable so equal sizes stay in column order
    contrib = contrib.iloc[order]
    top = contrib.iloc[:top_k]
    rest = float(contrib.iloc[top_k:].sum())  # zero when top_k covers every feature
    return CaseExplanation(base_value=float(base_value), raw_score=float(base_value + contrib.sum()),
                           contributions=contrib, top=top, rest=rest)


def case_explanation(model, row, top_k: int = 8) -> CaseExplanation:
    """shap for one transaction, row can be a series or a one row frame with at least the model columns"""
    X = row.to_frame().T if isinstance(row, pd.Series) else row  # a series from df.loc[i] becomes one row
    if len(X) != 1:
        raise ValueError(f"case_explanation takes one transaction, got {len(X)} rows")
    X = X[models.MODEL_FEATURES].astype(float)  # loc on a mixed frame gives object dtype, shap wants numbers
    res = shap_values(model, X)
    return case_from_values(res.values[0], res.base_value, res.features, top_k)


def waterfall_figure(case: CaseExplanation, title: str | None = None) -> Figure:
    """bars walk from the base value through the top features and the rest to the case score, in log odds"""
    labels, steps = list(case.top.index), list(case.top.to_numpy())
    colors = [HIGHLIGHT if v > 0 else SERIES[0] for v in steps]  # red towards fraud, blue towards legit
    n_rest = len(case.contributions) - len(case.top)
    if n_rest:
        labels.append(f"other {n_rest} features")  # one bar for everything outside top_k
        steps.append(case.rest)
        colors.append(NEUTRAL)
    steps = np.array(steps)
    starts = case.base_value + np.concatenate([[0.0], np.cumsum(steps)[:-1]])  # each bar starts where the last one ended
    ends = starts + steps
    fig = Figure(figsize=(7.5, 0.42 * len(steps) + 2.2))  # taller for more bars
    ax = fig.add_subplot()
    y = np.arange(len(steps))[::-1]  # first step on top so it reads down like a list
    ax.barh(y, steps, left=starts, color=colors, height=0.6)
    lo = min(starts.min(), ends.min())
    hi = max(starts.max(), ends.max())
    pad = 0.04 * (hi - lo) or 0.1  # fallback if every step is zero
    for yi, a, b, v in zip(y, starts, ends, steps):
        ax.text(max(a, b) + pad / 2, yi, f"{v:+.2f}", va="center", fontsize=8, color="#333333")  # value just right of the bar
    ax.set_yticks(y, labels)
    ax.axvline(case.base_value, color=NEUTRAL, ls="--", lw=1)  # where every case starts
    ax.axvline(case.raw_score, color="#333333", lw=1)  # where this case ends
    ax.set_xlim(lo - pad, hi + 4 * pad)  # room on the right for the value labels
    ax.set_xlabel("log odds (right = towards fraud), dashed = base value, solid = this case")
    ax.set_title(title or f"base {case.base_value:.2f} to score {case.raw_score:.2f} log odds, "
                          f"fraud probability {case.probability:.3f}", loc="left", fontsize=10)
    _clean(ax)
    fig.text(0.01, 0.01, case.note, fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))  # strip at the bottom for the pca note
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full", "extract"], default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img", type=Path, default=IMG / "shap_summary.png")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--case-img", type=Path, default=IMG / "shap_case.png")
    ap.add_argument("--top-k", type=int, default=8)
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
    margin = raw_margin(model, X)
    i = int(np.argmax(margin))  # first alert in a queue sorted by score, ties go to the earlier row
    case = case_from_values(res.values[i], res.base_value, res.features, args.top_k)
    row = test.iloc[i]
    waterfall_figure(case, title=f"highest scored test transaction: amount {row['Amount']:.2f}, "
                                 f"fraud probability {case.probability:.4f}").savefig(args.case_img, dpi=150)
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
        "top_case": {  # the waterfall in --case-img
            "test_row": int(i),  # position in the time sorted test part
            "time": float(row["Time"]),
            "amount": float(row["Amount"]),
            "is_fraud": bool(row["Class"] == 1),
            "raw_score": case.raw_score,
            "model_margin": float(margin[i]),  # what the model itself says, should match raw_score
            "probability": case.probability,
            "top_k": args.top_k,
            "top": [{"feature": f, "shap": float(v), "value": float(row[f])} for f, v in case.top.items()],
            "rest": case.rest,
        },
    }, indent=2))
    print(f"explained {len(X)} test rows, base value {res.base_value:.4f}, max |shap sum + base - margin| {gap:.2e}")
    for r in rank.itertuples():
        print(f"{r.rank:>2} {r.feature:<7} {r.mean_abs_shap:.4f} {r.share:6.1%}"
              f"  fraud {r.mean_shap_fraud:+.3f} legit {r.mean_shap_legit:+.3f}")
    print(f"top case test row {i} amount {row['Amount']:.2f} fraud {int(row['Class'])} "
          f"score {case.raw_score:.4f} log odds p {case.probability:.4f}")
    for f, v in case.top.items():
        print(f"  {f:<7} value {row[f]:+9.3f} shap {v:+.4f}")
    print(f"  other {len(case.contributions) - len(case.top)} features {case.rest:+.4f}")
    print(f"saved {args.img}, {args.case_img} and {out}")


if __name__ == "__main__":
    main()
