"""streamlit page: pick a review fee, see the cost curve, the threshold it implies and the alerts it raises"""

import numpy as np
import streamlit as st

from fraud_triage import capacity, cost, data, evaluate, explain, models, pipeline, plots
from fraud_triage.split import time_split

st.set_page_config(page_title="fraud-triage", layout="wide")


@st.cache_resource
def load_scores():
    if data.RAW_PATH.exists():
        df, source = data.load_full(fetch=False), "full"
    else:
        df, source = data.load_extract(), "extract"  # fallback so the page opens on a fresh clone
    sp = time_split(df)  # one split so all three models are scored on the same test rows
    test_scores = {}
    for name in models.BUILDERS:
        if name == "xgboost" and source == "full" and pipeline.XGB_FULL.exists():
            _, model, val_m, test_m = pipeline.saved_parts(df)  # the committed fit, so the page matches the readme on any os
        else:
            model, val_m, test_m = pipeline.score_split(sp, name)
        test_scores[name] = test_m["score"].to_numpy()
        if name == "xgboost":
            xgb, val, test = model, val_m, test_m  # the cost view and shap stay on xgboost
    return source, xgb, val, test, test_scores


source, xgb, val, test, test_scores = load_scores()
st.title("fraud-triage: cost-aware alert threshold")
if source == "extract":
    st.warning("running on the small test extract (fraud rate inflated to about 8 percent). "
               "run python scripts/fetch_data.py for the real numbers.")

fee = st.sidebar.slider("review fee per alert ($)", 0.5, 50.0, 5.0, 0.5)
per_day = st.sidebar.slider("alerts reviewed per day", 10, 1000, 100, 10, key="per_day")  # what the team can staff, no fee involved

chosen = cost.best_threshold(val["Class"], val["score"], val["Amount"], fee)  # picked on validation only
on_test = cost.cost_at(test["Class"], test["score"], test["Amount"], chosen.threshold, fee)
default = cost.cost_at(test["Class"], test["score"], test["Amount"], 0.5, fee)
nothing = cost.cost_at(test["Class"], test["score"], test["Amount"], np.inf, fee)

c1, c2, c3, c4 = st.columns(4)
c1.metric("threshold (from validation)", "flag nothing" if np.isinf(chosen.threshold) else f"{chosen.threshold:.4f}")
c2.metric("test cost at threshold", f"${on_test.total:,.0f}")
c3.metric("test cost at 0.5", f"${default.total:,.0f}")
c4.metric("test cost flagging nothing", f"${nothing.total:,.0f}")
st.caption(f"test part: {len(test)} transactions, {int(test['Class'].sum())} frauds. "
           f"at the chosen threshold: {on_test.alerts} alerts, {on_test.caught_frauds} frauds caught, "
           f"${on_test.caught_amount:,.0f} of fraud stopped. "
           f"test average precision {evaluate.average_precision(test['Class'], test['score']):.3f}.")

st.subheader("daily alert budget on test")
by_rule = capacity.compare(test, per_day)  # top n of each day by xgboost score vs the n largest amounts
model_r, amount_r = by_rule["model"], by_rule["amount"]
gap = model_r.caught_amount - amount_r.caught_amount
b1, b2, b3 = st.columns(3)
b1.metric("fraud $ caught, model ranking", f"${model_r.caught_amount:,.2f}",
          delta=f"{'-' if gap < 0 else '+'}${abs(gap):,.2f} vs largest amounts")  # sign up front so streamlit colours it
b2.metric("fraud $ caught, largest amounts", f"${amount_r.caught_amount:,.2f}")
b3.metric("fraud $ in test part", f"${model_r.total_fraud_amount:,.2f}")  # the ceiling for both rules
days = sorted(model_r.alerts_by_day)
hours = test["Time"].agg(["min", "max"]) / 3600
st.caption(f"{per_day} reviews a day: model ranking catches {model_r.caught_frauds} of {model_r.total_frauds} frauds "
           f"({model_r.share_amount_caught:.1%} of fraud dollars), largest amounts {amount_r.caught_frauds} frauds "
           f"({amount_r.share_amount_caught:.1%}), with {model_r.alerts} reviews each. "
           f"the test part covers hours {hours['min']:.1f} to {hours['max']:.1f}, "
           f"{'day ' + str(days[0]) + ' only' if len(days) == 1 else str(len(days)) + ' days'}, "
           "so a budget here is spent on less than a full day. "
           "this view ignores the fee and the threshold above, the queue below still uses the threshold")

curve = cost.cost_curve(test["Class"], test["score"], test["Amount"], fee)
left, right = st.columns(2)
left.subheader("XGBoost cost on test")
left.pyplot(plots.cost_curve_figure(curve, chosen.threshold, 0.5))
right.subheader("precision-recall on test, all models")
right.pyplot(plots.pr_curve_figure(test_scores, test["Class"]))

st.subheader("alert queue on test")
queue = cost.alert_queue(test, chosen.threshold)  # empty when validation says flag nothing
if queue.empty:
    st.info("at this fee the cheapest choice on validation is to flag nothing, so there is no queue")
else:
    st.caption(f"{len(queue)} alerts at threshold {chosen.threshold:.4f}, highest score first. "
               "fraud is the true label, which an analyst would only learn after review. "
               "pick a row to see why the model flagged it")
    picked = st.dataframe(
        queue, key="queue", on_select="rerun", selection_mode="single-row", hide_index=True,
        column_config={
            "row": st.column_config.NumberColumn("test row", help="position in the time sorted test part"),
            "hour": st.column_config.NumberColumn("hour", format="%.2f"),
            "amount": st.column_config.NumberColumn("amount", format="%.2f"),
            "score": st.column_config.NumberColumn("score", format="%.4f"),
        },
    )
    rows = picked.selection.rows
    i = rows[0] if rows and rows[0] < len(queue) else 0  # nothing picked or a stale pick after the fee moved falls back to the top alert
    case_row = queue.iloc[i]
    case = explain.case_explanation(xgb, test.iloc[int(case_row["row"])])
    st.subheader(f"why alert {i + 1} of {len(queue)} was flagged")
    st.pyplot(explain.waterfall_figure(case, title=(
        f"test row {int(case_row['row'])}: amount {case_row['amount']:.2f}, "
        f"{'fraud' if case_row['fraud'] else 'legit'}, fraud probability {case.probability:.4f}")))
