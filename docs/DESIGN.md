# Design: fraud-triage

## Problem
A fraud analyst can only review a limited number of alerts, and only about 0.17 percent of card transactions are fraud, so accuracy and a default 0.5 cut-off are useless. A missed 900 dollar fraud costs far more than a wasted review. This project scores transactions with a model, then picks the alert threshold from money: a missed fraud costs its transaction amount and each alert costs a fixed review fee. Models are compared with precision-recall measures on a time-ordered split (train on the early hours, test on the later ones, as in production). The threshold is chosen on validation data only and then checked on untouched test data. A second view shows what happens when the team can review only a fixed number of alerts per day. For each flagged case a SHAP chart shows which features pushed the score up. The write-up states plainly that the public features are anonymised PCA components, so SHAP explains the model but not business reasons.

Target roles: Data science and data analyst interns, machine learning interns, risk and fraud analytics, business analyst roles that need model evaluation and explainability

## Data (real, public)
- ULB / Worldline credit card fraud detection: 284,807 European card transactions over two days in September 2013, 492 frauds. Mirrored on OpenML as dataset 1597 and loadable without an account through scikit-learn fetch_openml(data_id=1597): https://www.openml.org/d/1597 (Database Contents License (DbCL) v1.0, as stated by the dataset authors (Machine Learning Group, ULB))

Project type: forecasting-or-optimization-model

## Architecture
ml-model-service; UI: single-page-visualization; stack: Python 3.11, pandas, scikit-learn, XGBoost, SHAP, Streamlit, Matplotlib, pytest, joblib

## Modules
- data.py: downloads the OpenML parquet file for dataset 1597 once, caches it on disk, checks row count (284,807) and fraud count (492). Changed from fetch_openml: OpenML marks Time as the row id attribute and fetch_openml drops row id columns, but the time split needs Time (see docs/DATA.md)
- split.py: time-ordered split into train, validation and test by the Time column, with no shuffling and fraud counts reported per part
- models.py: logistic regression baseline, random forest and XGBoost with class weighting (scale_pos_weight), same split for all
- evaluate.py: PR-AUC, recall at fixed precision, precision at fixed recall, bootstrap confidence intervals, comparison with the 0.17 percent no-skill line
- cost.py: cost of a threshold = sum of missed fraud amounts + review fee x alerts; picks the cheapest threshold on validation and reports the test cost
- capacity.py: for a budget of N alerts per day, ranks by score and reports fraud amount caught versus an amount-only rule
- explain.py: SHAP global summary and a per-transaction waterfall for flagged cases, with a note on PCA features
- pipeline.py: runs all three models end to end on one split, writes reports/results_*.json and then the page's saved folder; loads the committed XGBoost fit
- artifact.py: saves and loads reports/app_<data>/ (model, scored parts, SHA-256 of the data) so the page skips training when the key matches
- plots.py: precision-recall curves and the cost against alerts chart, shared by the page and the README figures
- bench.py: the full benchmark behind reports/benchmark.json and the README Results tables
- tables.py: the markdown tables of a benchmark dict (terminal, CI summary, README block), split out of bench.py so running and formatting are apart
- the README Architecture section draws every module with one arrow per import plus the page's load sequence, and tests/test_architecture.py checks both against the code
- app.py: Streamlit page with a cost-per-review slider, threshold curve, PR curve, alert queue and SHAP chart for the selected case
- docs/HOW_IT_WORKS.md and a short precision and recall write-up with the real measured numbers

## Results to measure
- PR-AUC (average precision) on the held-out last part of the timeline for each of three models, with bootstrap 95 percent intervals, against the no-skill baseline of about 0.0017
- Recall at 90 percent precision and precision at 80 percent recall on test
- Total cost in dollars on test at the validation-chosen threshold versus the default 0.5 cut-off versus flagging nothing (cost is all fraud amount) at review fees of 2, 5 and 20 dollars
- Gap between the cost-optimal threshold on validation and on test, to show how stable the choice is
- Share of fraud dollars caught when reviewing only the top 50, 100 and 200 alerts per day, compared with a rule that reviews the largest amounts

## Tests
- cost function on a hand-built 8-row table: the missed amounts, alert count and total cost are worked out on paper and asserted
- threshold chooser on a toy score list where the cheapest cut-off is found by hand, including a tie case
- time split has no row of a later part earlier than any row of an earlier part, and the three parts add up to 284,807 rows
- average precision on a 6-item example matches the value computed by hand
- capacity ranking returns exactly N alerts per day and never more than the number of rows that day
- SHAP values plus the base value add up to the model's raw score for a sample of rows

## Demo
Screenshot of the Streamlit page: left a cost-versus-threshold curve with the chosen threshold marked and the default 0.5 shown for comparison, right the precision-recall curves of the three models with the no-skill line, and below an alert queue table where the selected flagged transaction shows a SHAP waterfall chart of the top features raising its score. A sidebar slider sets the review fee and the daily alert budget, and the headline numbers update to show dollars of fraud caught and total cost.
