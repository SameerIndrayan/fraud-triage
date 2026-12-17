# Changelog

## [Unreleased]

- Added logistic regression and random forest baselines next to XGBoost; the pipeline and benchmark now train all three on the same time split and seed and report one metrics row per model ([#22])
- Added stratified bootstrap 95 percent intervals (`evaluate.bootstrap_ci`) for average precision and recall at 90 percent precision; the benchmark reports them for every model ([#23])
- Added `plots.py` with precision-recall curves for all three models plus the no-skill line, and the cost curve; the Streamlit page shows the PR curves next to the cost curve, and `python -m fraud_triage.plots` saves `docs/img/pr_curves.png` ([#24])
- README Results tables are now written by `python -m fraud_triage.bench --data full --save --readme` from the same full data run as `reports/benchmark.json`, and a test fails if any table number differs from the json; the bench also times the bootstrap per model ([#25])
