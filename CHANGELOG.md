# Changelog

## [Unreleased]

- Added logistic regression and random forest baselines next to XGBoost; the pipeline and benchmark now train all three on the same time split and seed and report one metrics row per model ([#22])
- Added stratified bootstrap 95 percent intervals (`evaluate.bootstrap_ci`) for average precision and recall at 90 percent precision; the benchmark reports them for every model ([#23])
- Added `plots.py` with precision-recall curves for all three models plus the no-skill line, and the cost curve; the Streamlit page shows the PR curves next to the cost curve, and `python -m fraud_triage.plots` saves `docs/img/pr_curves.png` ([#24])
