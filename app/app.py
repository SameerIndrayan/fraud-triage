"""streamlit page: pick a review fee, see the cost curve and the threshold it implies"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from fraud_triage import cost, data, evaluate, pipeline

st.set_page_config(page_title="fraud-triage", layout="wide")


@st.cache_resource
def load_scores():
    if data.RAW_PATH.exists():
        df, source = data.load_full(fetch=False), "full"
    else:
        df, source = data.load_extract(), "extract"  # fallback so the page opens on a fresh clone
    _, _, val, test = pipeline.score_parts(df)
    return source, val, test


source, val, test = load_scores()
st.title("fraud-triage: cost-aware alert threshold")
if source == "extract":
    st.warning("running on the small test extract (fraud rate inflated to about 8 percent). "
               "run python scripts/fetch_data.py for the real numbers.")

fee = st.sidebar.slider("review fee per alert ($)", 0.5, 50.0, 5.0, 0.5)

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

curve = cost.cost_curve(test["Class"], test["score"], test["Amount"], fee)
fig, ax = plt.subplots(figsize=(8, 3.5))
finite = np.isfinite(curve["threshold"])
ax.plot(curve["threshold"][finite], curve["total"][finite], color="#2a6fbb", lw=1.5, label="test cost")
ax.axvline(0.5, color="#888888", ls="--", lw=1, label="default 0.5")
if np.isfinite(chosen.threshold):
    ax.axvline(chosen.threshold, color="#c0392b", lw=1.5, label="chosen on validation")
ax.set_xscale("logit")  # spreads out the crowded region near 0 and 1
ax.set_xlabel("alert threshold (logit scale)")
ax.set_ylabel("total cost ($)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)
