# Changelog

## [Unreleased]

- Added logistic regression and random forest baselines next to XGBoost; the pipeline and benchmark now train all three on the same time split and seed and report one metrics row per model ([#22])
- Added stratified bootstrap 95 percent intervals (`evaluate.bootstrap_ci`) for average precision and recall at 90 percent precision; the benchmark reports them for every model ([#23])
- Added `plots.py` with precision-recall curves for all three models plus the no-skill line, and the cost curve; the Streamlit page shows the PR curves next to the cost curve, and `python -m fraud_triage.plots` saves `docs/img/pr_curves.png` ([#24])
- README Results tables are now written by `python -m fraud_triage.bench --data full --save --readme` from the same full data run as `reports/benchmark.json`, and a test fails if any table number differs from the json; the bench also times the bootstrap per model ([#25])
- Added `cost.threshold_bootstrap` (spread of the cheapest validation threshold over 1,000 stratified resamples, and the test cost of each) and `cost.smoothed_best_threshold` (alert count with the lowest mean bootstrap cost); the benchmark and README report both choosers for every model at fees 2, 5 and 20 ([#26])
- Added `split.rolling_windows` (expanding train, validation and test blocks moving forward in time) and a `--windows N` option for the benchmark that refits every model per window and prints average precision and cost at the validation choice vs 0.5; the README shows the three-window results from the full data run ([#27])
- Added `capacity.py` for a fixed daily alert budget: reviews the top N transactions of each day (day = Time / 86400) by model score or by amount, with ties broken by earlier time, and reports frauds and fraud dollars caught for both rules; docs/HOW_IT_WORKS.md section 12 works a 2-day example by hand ([#28])
- The benchmark now reports the share of test fraud dollars caught at 50, 100 and 200 alerts per day for each model's ranking versus reviewing the largest amounts (`capacity.budget_report`), writes it to `reports/benchmark.json` and the README Results; on the full data the largest-amount rule caught no fraud at any of the three budgets ([#29])
- Random forest scores now come out identical bit for bit on every call: `models.score` predicts with one thread so the tree probabilities are summed in a fixed order (parallel predict summed them in thread finish order and moved thresholds by one float step between runs, which failed the window test on CI) ([#29])
