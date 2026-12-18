# Changelog

All notable changes to this project are listed here, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). The package version is `fraud_triage.__version__` and `version` in `pyproject.toml`; a test checks that it has a heading here.

## [Unreleased]

### Added

- Release v1.0.0 ([#42]).
- `docs/WORKED_EXAMPLE.md` walks the method on 30 made up transactions a reader can check by hand: the time split, the cut-off picked on validation at a fee of 5 (0.40, cost 20), that cut-off on test (110 against 135 at 0.5 and 25 in hindsight) and average precision (0.5889); the README links it and `tests/test_worked_example.py` runs the code on the doc's own tables ([#48])

### Changed

- The markdown tables moved from `bench.py` to a new `tables.py` that only formats a benchmark dict and imports nothing from the package; `bench.py` keeps the run, the README block and the CI summary (132 lines instead of 386). `bench.to_markdown` and `bench.readme_results` still work since `bench` imports them, but `LABELS`, `window_tables` and `capacity_table` are now only in `tables`. The printed tables, the CI summary and the README block are unchanged character for character ([#47])

### Fixed

- Fraud labels given as the strings `'0'` and `'1'` (how the raw OpenML parquet stores `Class`) were all read as fraud by `cost` and `capacity`, because `bool('0')` is true: on the 8 row capacity toy table that reported 8 frauds and $2,250 of fraud instead of 4 and $440. Both modules now read labels through `cost.labels`, which converts `'0'`/`'1'`, bools and floats and raises on anything other than 0 or 1 (2, -1, nan, words) ([#46])

## [1.0.0] - 2026-12-18

The design in docs/DESIGN.md is complete. Three class weighted models (logistic regression, random forest, XGBoost) are trained on one time split of the 284,807 ULB transactions and judged with precision-recall measures and stratified bootstrap intervals: on the 56,962 row test part (75 frauds) average precision is 0.7451, 0.8062 and 0.7882 against a no-skill line of 0.0013, with overlapping 95 percent intervals. The alert threshold is picked on validation from money (missed fraud amounts plus a review fee per alert), its stability is measured by resampling, and three rolling time windows repeat the test on later periods. A daily budget view compares the model ranking with reviewing the largest amounts (at 100 a day XGBoost catches 5,093.21 of 7,729.26 test fraud dollars, the amount rule nothing), and SHAP explains the XGBoost score globally and for each alert. The Streamlit page brings these together and loads a saved fit instead of training on start. Every README number comes from `reports/benchmark.json`, rerun for this release on the full data.

### Added

- Added logistic regression and random forest baselines next to XGBoost; the pipeline and benchmark now train all three on the same time split and seed and report one metrics row per model ([#22])
- Added stratified bootstrap 95 percent intervals (`evaluate.bootstrap_ci`) for average precision and recall at 90 percent precision; the benchmark reports them for every model ([#23])
- Added `plots.py` with precision-recall curves for all three models plus the no-skill line, and the cost curve; the Streamlit page shows the PR curves next to the cost curve, and `python -m fraud_triage.plots` saves `docs/img/pr_curves.png` ([#24])
- Added `cost.threshold_bootstrap` (spread of the cheapest validation threshold over 1,000 stratified resamples, and the test cost of each) and `cost.smoothed_best_threshold` (alert count with the lowest mean bootstrap cost); the benchmark and README report both choosers for every model at fees 2, 5 and 20 ([#26])
- Added `split.rolling_windows` (expanding train, validation and test blocks moving forward in time) and a `--windows N` option for the benchmark that refits every model per window and prints average precision and cost at the validation choice vs 0.5; the README shows the three-window results from the full data run ([#27])
- Added `capacity.py` for a fixed daily alert budget: reviews the top N transactions of each day (day = Time / 86400) by model score or by amount, with ties broken by earlier time, and reports frauds and fraud dollars caught for both rules; docs/HOW_IT_WORKS.md section 12 works a 2-day example by hand ([#28])
- The benchmark now reports the share of test fraud dollars caught at 50, 100 and 200 alerts per day for each model's ranking versus reviewing the largest amounts (`capacity.budget_report`), writes it to `reports/benchmark.json` and the README Results; on the full data the largest-amount rule caught no fraud at any of the three budgets ([#29])
- Added `explain.py`: exact SHAP values for the XGBoost model (`shap.TreeExplainer`), a mean absolute SHAP ranking of all 29 features with per-class means, and `python -m fraud_triage.explain` that saves `docs/img/shap_summary.png` and `reports/shap_global_full.json`; the README shows the top features from the full data run ([#30])
- Added `explain.case_explanation` and `explain.waterfall_figure`: for one transaction, the features that pushed its score up and down the most (the rest summed so base value plus parts equals the raw score) drawn as a waterfall with a fixed note that V1 to V28 are PCA components; `python -m fraud_triage.explain` also saves `docs/img/shap_case.png` for the highest scored test transaction ([#31])
- The Streamlit page now has an alert queue under the curves: the test transactions flagged at the validation threshold, highest score first, with hour, amount, score and the true label (`cost.alert_queue`); picking a row draws that transaction's SHAP waterfall, and the top alert is shown until one is picked ([#32])
- The Streamlit page now has a reviews-per-day slider in the sidebar and shows the test fraud dollars caught by the XGBoost ranking and by reviewing the largest amounts at that budget (`capacity.compare`), next to the test part's total fraud amount; at 100 a day on the full data that is $5,093.21 against $0.00 of $7,729.26 ([#33])
- Added `docs/PRECISION_RECALL.md`, a short precision and recall write-up with a worked XGBoost example from the test part; every cost row in `reports/benchmark.json` now also stores the `precision` and `recall` of its alerts, and a test checks that each number in the write-up is in that file ([#36])
- The README now shows the CI status badge, and each CI run posts the full data benchmark tables to its job summary page: `python -m fraud_triage.bench --summary [PATH]` appends the printed tables to PATH, or to `$GITHUB_STEP_SUMMARY` when no path is given, and stops before running if neither is there ([#39])
- The README now ends with What I learned (imbalanced evaluation, cost-based thresholds, the limits of SHAP on PCA features, each tied to a benchmark number) and Next steps (calibration, chargeback costs, drift checks); a test checks that every number in both sections is in `reports/benchmark.json` and that the required headings are there in order ([#41])

### Changed

- Version 1.0.0 in `pyproject.toml` and `fraud_triage.__version__`; the full data benchmark with three windows was rerun for the release and every accuracy, cost, budget and window number came out the same as before (only the timings moved), the README results block and `reports/benchmark.json` were rewritten from that run and the page GIF recaptured; `tests/test_version.py` checks that the two version strings agree and that this heading has a summary and bullets
- README Results tables are now written by `python -m fraud_triage.bench --data full --save --readme` from the same full data run as `reports/benchmark.json`, and a test fails if any table number differs from the json; the bench also times the bootstrap per model ([#25])
- The seed 0 XGBoost fit behind the README is now committed as `reports/xgboost_full.json` (`scripts/save_model.py`) and the page and the full data queue tests load it (`pipeline.saved_parts`): a refit on the Linux CI runner gave a different model (0.0974 and 226 alerts at $2 instead of 0.1287 and 203) because XGBoost's row and column sampling depends on the C++ standard library; a test checks the saved fit matches `reports/benchmark.json` at all three fees, and the full data page test gets 600 s since it still fits the forest on CI ([#32])
- The Streamlit page no longer trains on every start: `python -m fraud_triage.pipeline` saves the XGBoost model, the scored validation and test parts, all three models' test scores and a SHA-256 checksum of the data to `reports/app_<data>/` (`artifact.py`), and the page loads it when the checksum and the rest of the key match, otherwise trains and says why in the sidebar; on the full data the first render took 2.2 s instead of 8.8 s on a 28-core machine ([#34])
- The cost chart on the Streamlit page now shows cost against the number of test alerts on a log axis with the score cut-off on the top axis, clips the y axis to the region around the cheapest point, and marks the 0.5 cut-off, the validation choice and the hindsight best on test with their alerts and cost; a caption gives the gap to the hindsight best, and `python -m fraud_triage.plots` also saves `docs/img/cost_curve.png` ([#35])
- New README captures of the running page on the full data: `scripts/screenshot.py` saves the whole page as `docs/img/app_full.png` and a short GIF `docs/img/app_demo.gif` (fee slider moved from $5 to $10, the 10th alert picked, its SHAP waterfall shown) with headless Chrome; they replace the older `docs/img/app_cost_curve.png` ([#37])
- The README architecture section is redrawn from the code: the diagram shows every module in `src/fraud_triage` (including `capacity.py`, `explain.py`, `plots.py`, `artifact.py` and `__init__.py`) with one arrow per import and the files they read and write, the module table has a row for each, and a new sequence diagram shows what the Streamlit page does on load (data, checksum, load the saved folder or train, then the views); `tests/test_architecture.py` reads every import with `ast` and fails if the diagram, the table or the functions the sequence names drift from the code ([#38])
- `CHANGELOG.md` now follows Keep a Changelog: a dated 0.1.0 heading for the foundation, the merged pull requests under Unreleased grouped into Added, Changed and Fixed, and a link for every pull request; `tests/test_changelog.py` checks that the package version has a heading and that every merged pull request in `git log` has a bullet ([#40])

### Fixed

- Random forest scores now come out identical bit for bit on every call: `models.score` predicts with one thread so the tree probabilities are summed in a fixed order (parallel predict summed them in thread finish order and moved thresholds by one float step between runs, which failed the window test on CI) ([#29])

## [0.1.0] - 2026-12-17

The foundation, committed straight to `main` before the first pull request.

### Added

- `data.py` downloads the ULB credit card data (OpenML dataset 1597, parquet) and stops if the row count is not 284,807 or the fraud count is not 492; `scripts/fetch_data.py` fetches it, and `data/extract/creditcard_extract.csv.gz` (all 492 frauds plus 2 percent of the legitimate rows) lets the tests run offline
- `split.time_split`: a time ordered train, validation and test split (60/20/20) that keeps transactions with the same `Time` in one part
- `cost.py`: the cost of a threshold as the missed fraud amount plus a review fee per alert, a cost curve over every distinct score and a cheapest threshold chooser with a fixed tie rule
- `evaluate.py`: average precision, the no-skill line, recall at a minimum precision and precision at a minimum recall, with hand checked tests
- `models.py`: a class weighted XGBoost model (`scale_pos_weight`) trained without the `Time` column
- `pipeline.py`: picks the threshold on validation and costs it on test; `bench.py` reports the test precision-recall measures, the costs at review fees of 2, 5 and 20 and the timings to `reports/benchmark.json`
- A first Streamlit page (`app/app.py`) with a review fee slider and the test cost curve
- CI on GitHub Actions that runs the offline tests, then the full data tests and the benchmark, on every push and pull request
- README, docs/DESIGN.md, docs/DATA.md, docs/HOW_IT_WORKS.md and docs/ROADMAP.md

[Unreleased]: https://github.com/SameerIndrayan/fraud-triage/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/SameerIndrayan/fraud-triage/compare/4a8890e...v1.0.0
[0.1.0]: https://github.com/SameerIndrayan/fraud-triage/tree/4a8890e
[#22]: https://github.com/SameerIndrayan/fraud-triage/pull/22
[#23]: https://github.com/SameerIndrayan/fraud-triage/pull/23
[#24]: https://github.com/SameerIndrayan/fraud-triage/pull/24
[#25]: https://github.com/SameerIndrayan/fraud-triage/pull/25
[#26]: https://github.com/SameerIndrayan/fraud-triage/pull/26
[#27]: https://github.com/SameerIndrayan/fraud-triage/pull/27
[#28]: https://github.com/SameerIndrayan/fraud-triage/pull/28
[#29]: https://github.com/SameerIndrayan/fraud-triage/pull/29
[#30]: https://github.com/SameerIndrayan/fraud-triage/pull/30
[#31]: https://github.com/SameerIndrayan/fraud-triage/pull/31
[#32]: https://github.com/SameerIndrayan/fraud-triage/pull/32
[#33]: https://github.com/SameerIndrayan/fraud-triage/pull/33
[#34]: https://github.com/SameerIndrayan/fraud-triage/pull/34
[#35]: https://github.com/SameerIndrayan/fraud-triage/pull/35
[#36]: https://github.com/SameerIndrayan/fraud-triage/pull/36
[#37]: https://github.com/SameerIndrayan/fraud-triage/pull/37
[#38]: https://github.com/SameerIndrayan/fraud-triage/pull/38
[#39]: https://github.com/SameerIndrayan/fraud-triage/pull/39
[#40]: https://github.com/SameerIndrayan/fraud-triage/pull/40
[#41]: https://github.com/SameerIndrayan/fraud-triage/pull/41
[#42]: https://github.com/SameerIndrayan/fraud-triage/pull/42
[#46]: https://github.com/SameerIndrayan/fraud-triage/pull/46
[#47]: https://github.com/SameerIndrayan/fraud-triage/pull/47
[#48]: https://github.com/SameerIndrayan/fraud-triage/pull/48
