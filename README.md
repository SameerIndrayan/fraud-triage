# fraud-triage

[![ci](https://github.com/SameerIndrayan/fraud-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerIndrayan/fraud-triage/actions/workflows/ci.yml)

Scores card transactions for fraud with three models (logistic regression, random forest, XGBoost) and picks the alert threshold from money instead of from a default 0.5 cut-off. Built on the public ULB credit card fraud data (284,807 transactions, 492 frauds).

Version 1.0.0 completes the plan in [docs/DESIGN.md](docs/DESIGN.md): the foundation plus the two baseline models, bootstrap intervals, precision-recall curves, a study of how stable the cost-optimal threshold is, rolling time windows that repeat the test on three later periods, a daily alert budget that compares the model ranking with a largest-amount rule at 50, 100 and 200 reviews a day, a global SHAP ranking of the features behind the XGBoost score, a SHAP waterfall for a single flagged transaction, an alert queue in the Streamlit page that draws that waterfall for whichever alert is picked, a reviews-per-day slider in the page that shows what each staffing level catches, a saved model and score folder the page loads instead of training on every start, a cost chart drawn against the number of alerts with the useful region in view, a precision and recall write-up that quotes only the saved benchmark, a new screenshot and GIF of the finished page, and short What I learned and Next steps sections at the end. For the release the full benchmark was rerun and every accuracy, cost, budget and window number below came out the same as the run before it; only the timings changed. The order the pieces were built in is in [docs/ROADMAP.md](docs/ROADMAP.md). What changed in each release and pull request is in [CHANGELOG.md](CHANGELOG.md).

![the streamlit page on the full data: the review fee slider moves from $5 to $10, then the 10th alert in the queue is picked and its SHAP waterfall is shown](docs/img/app_demo.gif)

The GIF above is the running page on the full data (XGBoost, seed 0, the saved fit in `reports/xgboost_full.json`). The review fee moves from $5 to $7.50 to $10; at $10 the threshold picked on validation is 0.9676, which raises 62 test alerts for a test cost of $4,255. Then the 10th alert is picked (test row 35479, amount 127.14, a fraud scored 0.9998), and its waterfall shows V14 +3.41, V10 +1.51 and V12 +1.01 as the largest pushes towards fraud. `tests/test_app.py::test_gif_numbers_in_readme` recomputes these numbers. The whole page at the default $5 fee, from the headline costs down to the waterfall of the top alert:

![full streamlit page at a $5 fee: headline costs, daily alert budget at 100 reviews a day, the XGBoost test cost curve, the precision-recall curves of all three models, the alert queue with 203 alerts and the SHAP waterfall of the top alert](docs/img/app_full.png)

## Problem

A fraud team can only review so many alerts, and only about 0.17 percent of transactions are fraud. Accuracy is useless at that rate (flagging nothing is 99.8 percent accurate), and the 0.5 cut-off a classifier ships with has no link to what a missed fraud or a wasted review costs. A missed 900 dollar fraud costs far more than one analyst review.

## Approach

1. Split the two days of transactions by time: the first 60 percent of rows for training, the next 20 percent for validation, the last 20 percent for test. Nothing is shuffled, so the model is always tested on transactions that happened after the ones it learned from.
2. Train three models on the same training part with the same seed, each weighted so the rare class is not ignored: logistic regression (standardised features, `class_weight='balanced'`), random forest (`class_weight='balanced_subsample'`) and XGBoost (`scale_pos_weight` = legit-to-fraud ratio of the training part). The two baselines show whether boosting is worth its extra complexity. `Time` is not used as a feature.
3. Judge the ranking with precision-recall measures (average precision, recall at 90 percent precision, precision at 80 percent recall), compared with the no-skill line, which equals the fraud rate. Average precision and recall at 90 percent precision get a 95 percent interval from 1,000 bootstrap resamples of the test rows, drawn separately for frauds and legit rows so every resample has all 75 frauds.
4. Put a price on each threshold: cost = sum of the amounts of frauds that were not flagged + review fee x number of alerts. The cheapest threshold is found on validation only, then applied unchanged to test and compared with the 0.5 cut-off and with flagging nothing.
5. Measure how stable that choice is: resample the validation rows 1,000 times, let each resample pick its own cheapest threshold and apply each one to test. Next to the plain choice, report a smoothed choice: the number of alerts with the lowest mean cost over the resamples.
6. Repeat the whole thing on three forward time windows: cut the timeline into five blocks of equal rows, then train on blocks 1 to k, pick the threshold on block k + 1 and test on block k + 2, for k = 1, 2, 3. Each model is refit per window. This checks whether the model ranking and the cost savings hold on more than one test period.
7. For a team with a fixed number of analysts instead of a fee per alert: take the day from `Time` (seconds / 86400), review the N highest scores of each day and compare with reviewing the N largest amounts, in frauds and fraud dollars caught. Ties go to the earlier transaction. `capacity.py` has this with hand-checked tests, and the benchmark reports it at 50, 100 and 200 a day on the test part.
8. Explain the XGBoost score with SHAP (`shap.TreeExplainer`, exact for trees): every test transaction's log odds score is split into a base value plus one contribution per feature, and the mean absolute contribution ranks all 29 features. A test checks that the parts add back up to the model's raw score. For one flagged transaction, `explain.case_explanation` lists the features that pushed its score up and down the most and `explain.waterfall_figure` draws them as a waterfall from the base value to the case's score.
9. In the Streamlit page, list the test transactions flagged at the validation threshold, highest score first, with time, amount, score and the true label (`cost.alert_queue`). Picking a row draws its waterfall, so the analyst sees why that alert was raised. A second sidebar slider sets the reviews per day and the page shows the fraud dollars the XGBoost ranking and the largest-amount rule catch with that many reviews (`capacity.compare`).

How each step works, in more detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). The whole method on 30 made up transactions, small enough to check with a pencil (time split, cut-off picked on validation at a fee of 5, then judged on test; a test runs the code on its tables): [docs/WORKED_EXAMPLE.md](docs/WORKED_EXAMPLE.md). A short precision and recall write-up with a worked example from the test part, quoting only numbers from `reports/benchmark.json` (a test checks every number in it): [docs/PRECISION_RECALL.md](docs/PRECISION_RECALL.md). Data source and licence: [docs/DATA.md](docs/DATA.md).

## Architecture

Each arrow `a --> b` means module `b` imports module `a` at the top of the file, so it reads in the direction the data flows. A dotted arrow is an import made inside a function: `pipeline.py` imports `artifact.py` only in `main` to save the page's folder, and `plots.py` imports `pipeline.py` only in `xgboost_cost_figure` to score the parts for the saved cost chart. Grey boxes are files on disk. `tests/test_architecture.py` reads the imports of every module with `ast` and fails if an arrow is missing or extra, or if a module under `src/fraud_triage` is not in this diagram and the table below.

```mermaid
flowchart TB
    subgraph files[files on disk]
        raw[(data/raw/creditcard.parquet<br/>OpenML 1597, 284,807 rows)]
        extract[(data/extract<br/>committed test extract)]
        fit[(reports/xgboost_full.json<br/>committed seed 0 XGBoost fit)]
        appdir[(reports/app_full/<br/>meta.json with data SHA-256,<br/>xgboost.json, val and test parquet,<br/>test scores of all three models)]
        bjson[(reports/benchmark.json<br/>README Results tables)]
        img[(docs/img/*.png)]
    end
    subgraph pkg[src/fraud_triage]
        init[__init__.py<br/>package version]
        data[data.py<br/>download, count checks, extract]
        split[split.py<br/>time ordered 60/20/20,<br/>rolling windows]
        models[models.py<br/>logistic, random forest, XGBoost]
        evaluate[evaluate.py<br/>average precision, recall at precision,<br/>bootstrap intervals]
        cost[cost.py<br/>cost curve, cheapest threshold,<br/>bootstrap spread, alert queue]
        capacity[capacity.py<br/>top N per day by score<br/>vs largest amounts]
        pipeline[pipeline.py<br/>all models end to end,<br/>committed fit loader]
        artifact[artifact.py<br/>save and load the page's parts,<br/>checksum key]
        plots[plots.py<br/>PR curves, cost vs alerts]
        explain[explain.py<br/>SHAP ranking, per case waterfall]
        tables[tables.py<br/>markdown tables from<br/>a benchmark dict]
        bench[bench.py<br/>benchmark run, README block,<br/>CI summary]
    end
    app[app/app.py<br/>Streamlit page]

    data --> pipeline
    data --> artifact
    data --> plots
    data --> explain
    data --> bench
    data --> app
    split --> pipeline
    split --> artifact
    split --> plots
    split --> bench
    models --> pipeline
    models --> artifact
    models --> plots
    models --> explain
    models --> bench
    evaluate --> pipeline
    evaluate --> plots
    evaluate --> bench
    evaluate --> app
    cost --> pipeline
    cost --> plots
    cost --> bench
    cost --> app
    cost --> capacity
    capacity --> bench
    capacity --> app
    pipeline --> artifact
    pipeline --> explain
    pipeline --> bench
    pipeline --> app
    artifact --> app
    plots --> explain
    plots --> app
    explain --> app
    tables --> bench
    artifact -.-> pipeline
    pipeline -.-> plots

    raw ==> data
    extract ==> data
    fit ==> pipeline
    artifact ==> appdir
    appdir ==> artifact
    bench ==> bjson
    plots ==> img
    explain ==> img
    classDef file fill:#eeeeee,stroke:#888888
    class raw,extract,fit,appdir,bjson,img file
```

| module | job |
|---|---|
| `src/fraud_triage/__init__.py` | package docstring and `__version__` |
| `src/fraud_triage/data.py` | download the parquet file, check 284,807 rows and 492 frauds, load the extract |
| `src/fraud_triage/split.py` | time ordered train / validation / test split, tied timestamps stay in one part; `rolling_windows` for several forward splits |
| `src/fraud_triage/models.py` | class weighted logistic regression, random forest and XGBoost, and the registry the pipeline and bench loop over |
| `src/fraud_triage/evaluate.py` | precision-recall measures and stratified bootstrap 95 percent intervals |
| `src/fraud_triage/cost.py` | cost of a threshold, cost curve, cheapest threshold with a tie rule, bootstrap spread of that threshold, smoothed chooser, `alert_queue` (flagged rows sorted by score), `labels` (accepts only 0 and 1, so the raw OpenML strings '0' and '1' are read as numbers); each cost breakdown also gives the precision and recall of its alerts |
| `src/fraud_triage/capacity.py` | fixed daily alert budget: top N per day by model score or by amount, frauds and fraud dollars caught, deterministic ties, `budget_report` for the benchmark; reads labels through `cost.labels` |
| `src/fraud_triage/pipeline.py` | thin end-to-end run over all models that writes `reports/results_*.json` and then the page's folder through `artifact.py`; `saved_parts` scores the committed XGBoost fit `reports/xgboost_full.json` |
| `src/fraud_triage/artifact.py` | saves what the page needs to `reports/app_<data>/` (XGBoost json, scored validation and test parquet, test scores of all three models, `meta.json` with a SHA-256 of the data); `load_or_build` loads it when the checksum and the rest of the key match and trains otherwise |
| `src/fraud_triage/plots.py` | precision-recall curves of all models with the no-skill line; cost against alerts (log x, cut-off on the top axis, y clipped to the useful region) with the 0.5 cut-off, the validation choice and the hindsight best marked (`cost_marks`); used by the app and for `docs/img/pr_curves.png` and `docs/img/cost_curve.png` |
| `src/fraud_triage/explain.py` | SHAP values of the XGBoost model (`shap.TreeExplainer`), mean absolute SHAP ranking of all 29 features, summary figure `docs/img/shap_summary.png` and `reports/shap_global_full.json`; per case top features and waterfall figure `docs/img/shap_case.png` |
| `src/fraud_triage/tables.py` | turns a benchmark dict into markdown: the full tables the bench prints and posts to the CI summary (`to_markdown`) and the README Results block (`readme_results`); both share the same metric and cost row builders and import nothing from the package |
| `src/fraud_triage/bench.py` | benchmark run: test metrics with intervals, costs at three fees, threshold stability, per window results (`--windows N`), fraud dollars caught at 50, 100 and 200 alerts a day, timings; writes `reports/benchmark.json`, the README block and the CI summary through `tables.py` |
| `app/app.py` | Streamlit page: fee slider, headline costs, daily alert budget slider with fraud dollars caught per rule, cost curve, PR curves, alert queue with the SHAP waterfall of the picked alert |

### What happens when the page loads

`streamlit run app/app.py` runs the script top to bottom. The first block (data, checksum, load or train) sits in a function under `st.cache_resource`, so it runs once per reports folder; moving a slider or picking an alert reruns only the steps after it. The same test checks that every `module.function` named here exists in the code.

```mermaid
sequenceDiagram
    actor U as analyst
    participant A as app/app.py
    participant D as data.py
    participant R as artifact.py
    participant F as reports/app_full/
    participant M as models.py
    participant C as cost.py
    participant K as capacity.py
    participant P as plots.py
    participant E as explain.py

    U->>A: open the page
    A->>D: data.RAW_PATH exists?
    alt full data on disk
        A->>D: data.load_full(fetch=False)
    else fresh clone
        A->>D: data.load_extract()
    end
    D-->>A: transactions frame
    A->>R: artifact.load_or_build(df, source, folder)
    R->>R: artifact.expected_key: artifact.data_checksum (SHA-256 of features and labels),<br/>seed, model names, artifact.file_checksum of reports/xgboost_full.json
    R->>F: read meta.json
    alt meta.json there and artifact.stale_reason finds no difference
        R->>F: artifact.load: xgboost.json, val and test parquet, test scores
        R-->>A: parts, "loaded app_full"
    else missing or stale
        R->>M: artifact.build: time split, models.load_xgboost (committed fit)<br/>or models.fit, then models.score
        R-->>A: parts, "trained (why)"
    end
    A->>U: sidebar status, fee and reviews per day sliders
    A->>C: cost.best_threshold on validation, cost.cost_at on test (chosen, 0.5, flag nothing)
    A->>K: capacity.compare(test, per_day)
    A->>C: cost.cost_curve on test
    A->>P: plots.cost_curve_figure, plots.cost_marks, plots.pr_curve_figure
    A->>C: cost.alert_queue(test, threshold)
    A->>E: explain.case_explanation(xgb, picked row), explain.waterfall_figure
    A->>U: metrics, charts, alert queue, waterfall of the picked alert
```

The saved folder is what makes the first branch the usual one: on the full data the first render took 2.2 s with it and 8.8 s without (docs/ROADMAP.md item 13).

## Results

Produced by one run of this code on the full 284,807-row data:

```
python scripts/fetch_data.py
python -m fraud_triage.bench --data full --windows 3 --save --readme
```

`--save` writes [reports/benchmark.json](reports/benchmark.json) and `--readme` rewrites the block below from the same run, so the tables and the json cannot drift apart. `tests/test_readme_results.py` checks every number in these tables against benchmark.json.

<!-- bench results start -->
Full data, test part = last 20 percent of the timeline: 56,962 transactions, 75 frauds, 7,729.26 in fraud amount.

| model (test part) | average precision (PR-AUC) | 95% interval | no-skill | recall at 90% precision | 95% interval | precision at 80% recall |
|---|---|---|---|---|---|---|
| logistic regression | 0.7451 | 0.638 to 0.850 | 0.0013 | 0.6800 | 0.560 to 0.787 | 0.4918 |
| random forest | 0.8062 | 0.722 to 0.884 | 0.0013 | 0.7333 | 0.613 to 0.840 | 0.5042 |
| XGBoost | 0.7882 | 0.699 to 0.869 | 0.0013 | 0.7467 | 0.520 to 0.840 | 0.5310 |

Intervals: 2.5 and 97.5 percentiles over 1,000 stratified bootstrap resamples of the test rows (seed 0).

Costs with the XGBoost scores (the bench prints the same table for the other models):

| review fee | threshold (chosen on val) | test alerts | frauds caught | test cost at chosen | cost at 0.5 | cost flagging nothing | hindsight best on test (threshold) |
|---|---|---|---|---|---|---|---|
| 2 | 0.1287 | 203 | 62/75 | 2774.09 | 2820.05 | 7729.26 | 2670.73 (0.0372) |
| 5 | 0.1287 | 203 | 62/75 | 3383.09 | 3096.05 | 7729.26 | 2963.27 (0.9095) |
| 20 | 0.9676 | 62 | 56/75 | 4874.54 | 4476.05 | 7729.26 | 3938.27 (0.9095) |

How stable is the threshold: each of 1,000 stratified resamples of the validation rows picks its own cheapest threshold, and that threshold is applied to test. The smoothed choice is the alert count with the lowest mean cost over the same resamples (docs/HOW_IT_WORKS.md, section 10).

| model | review fee | resample thresholds (2.5% / median / 97.5%) | val alerts at them | test cost at them | single choice: threshold, test cost | smoothed choice: threshold (val alerts), test cost | cost at 0.5 |
|---|---|---|---|---|---|---|---|
| logistic regression | 2 | 0.8857 / 0.8857 / 1.0000 | 42 / 330 / 330 | 2867.28 / 2949.28 / 3445.97 | 0.8857, 2949.28 | 0.8725 (364), 2989.28 | 5377.30 |
| logistic regression | 5 | 0.8857 / 1.0000 / 1.0000 | 39 / 44 / 330 | 3595.97 / 3601.68 / 3822.28 | 1.0000, 3601.68 | 1.0000 (48), 3606.68 | 9931.30 |
| logistic regression | 20 | 1.0000 / 1.0000 / 1.0000 | 36 / 40 / 44 | 4341.63 / 4345.97 / 5479.41 | 1.0000, 4345.97 | 1.0000 (45), 4396.68 | 32701.30 |
| random forest | 2 | 0.0165 / 0.0265 / 0.7153 | 40 / 557 / 1146 | 2774.27 / 3293.89 / 4372.86 | 0.0265, 3293.89 | 0.0264 (612), 3377.89 | 2768.27 |
| random forest | 5 | 0.0265 / 0.0265 / 0.7355 | 38 / 557 / 557 | 2978.27 / 4709.89 / 4709.89 | 0.0265, 4709.89 | 0.0264 (597), 4844.89 | 2963.27 |
| random forest | 20 | 0.3225 / 0.3225 / 0.7863 | 33 / 50 / 50 | 3998.27 / 3998.27 / 5254.86 | 0.3225, 3998.27 | 0.2688 (53), 3821.01 | 3938.27 |
| XGBoost | 2 | 0.0164 / 0.1287 / 0.9910 | 41 / 183 / 1263 | 2774.09 / 2774.09 / 4440.68 | 0.1287, 2774.09 | 0.1110 (210), 2822.09 | 2820.05 |
| XGBoost | 5 | 0.1287 / 0.1287 / 0.9928 | 40 / 183 / 183 | 3383.09 / 3383.09 / 4221.41 | 0.1287, 3383.09 | 0.8190 (54), 2993.27 | 3096.05 |
| XGBoost | 20 | 0.9676 / 0.9676 / 0.9990 | 30 / 47 / 47 | 4874.54 / 4874.54 / 6701.50 | 0.9676, 4874.54 | 0.9088 (51), 3938.27 | 4476.05 |

Fixed number of reviews per day: review the top N test transactions of each day by model score, or the N largest amounts (docs/HOW_IT_WORKS.md, section 12). The test part runs from hour 40.3 to 48.0 and lies inside one day (day 1: 56,962 rows), so each budget is spent once. Share of the 7,729.26 test fraud dollars caught:

| alerts per day | rule | alerts | frauds caught | fraud dollars caught | share of fraud dollars |
|---|---|---|---|---|---|
| 50 | largest amounts | 50 | 0/75 | 0.00 | 0.0% |
| 50 | logistic regression score | 50 | 49/75 | 4,383.29 | 56.7% |
| 50 | random forest score | 50 | 49/75 | 3,499.91 | 45.3% |
| 50 | XGBoost score | 50 | 47/75 | 3,787.83 | 49.0% |
| 100 | largest amounts | 100 | 0/75 | 0.00 | 0.0% |
| 100 | logistic regression score | 100 | 59/75 | 5,094.21 | 65.9% |
| 100 | random forest score | 100 | 59/75 | 5,330.47 | 69.0% |
| 100 | XGBoost score | 100 | 58/75 | 5,093.21 | 65.9% |
| 200 | largest amounts | 200 | 0/75 | 0.00 | 0.0% |
| 200 | logistic regression score | 200 | 63/75 | 5,358.84 | 69.3% |
| 200 | random forest score | 200 | 64/75 | 5,371.37 | 69.5% |
| 200 | XGBoost score | 200 | 62/75 | 5,361.17 | 69.4% |

Rolling windows: the timeline is cut into 5 blocks of about equal row count. Window k trains every model on blocks 1 to k, picks the threshold on block k + 1 and is tested on block k + 2, so each test block is later than everything used to build it. Window 3 is the split in the tables above.

| window | train rows (frauds) | val rows (frauds) | test hours | test rows (frauds) | no-skill | AP logistic regression | AP random forest | AP XGBoost |
|---|---|---|---|---|---|---|---|---|
| 1 | 56,959 (157) | 56,962 (84) | 20.4 to 33.4 | 56,961 (119) | 0.0021 | 0.6783 | 0.8085 | 0.7882 |
| 2 | 113,921 (241) | 56,961 (119) | 33.4 to 40.3 | 56,963 (57) | 0.0010 | 0.7003 | 0.7709 | 0.7606 |
| 3 | 170,882 (360) | 56,963 (57) | 40.3 to 48.0 | 56,962 (75) | 0.0013 | 0.7451 | 0.8062 | 0.7882 |

| window | review fee | cost flagging nothing | logistic regression at val choice | logistic regression at 0.5 | random forest at val choice | random forest at 0.5 | XGBoost at val choice | XGBoost at 0.5 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 11280.75 | 4142.76 | 4586.76 | 3663.54 | 3884.76 | 3721.54 | 3702.54 |
| 1 | 5 | 11280.75 | 4178.13 | 7055.76 | 4038.54 | 4193.76 | 4186.54 | 4137.54 |
| 1 | 20 | 11280.75 | 5840.13 | 19400.76 | 5715.54 | 5738.76 | 6511.54 | 6312.54 |
| 2 | 2 | 12231.09 | 4910.68 | 6470.74 | 4696.09 | 4890.45 | 5279.64 | 4646.09 |
| 2 | 5 | 12231.09 | 5542.56 | 12806.74 | 5029.09 | 5025.45 | 6527.64 | 4904.09 |
| 2 | 20 | 12231.09 | 6112.56 | 44486.74 | 5660.45 | 5700.45 | 5759.68 | 6194.09 |
| 3 | 2 | 7729.26 | 2949.28 | 5377.30 | 3293.89 | 2768.27 | 2774.09 | 2820.05 |
| 3 | 5 | 7729.26 | 3601.68 | 9931.30 | 4709.89 | 2963.27 | 3383.09 | 3096.05 |
| 3 | 20 | 7729.26 | 4345.97 | 32701.30 | 3998.27 | 3938.27 | 4874.54 | 4476.05 |

Timings from the same run (Darwin arm64, python 3.11.16), fitting on the 170,882 training rows: logistic regression 0.35 s, random forest 6.10 s, XGBoost 0.64 s. Scoring the 56,962 test rows took 0.0035 s, 0.3096 s, 0.0086 s. The 1,000 bootstrap resamples took 10.1 s, 4.5 s, 10.1 s; the threshold study at three fees took 13.8 s, 13.1 s, 13.8 s. The rolling windows took 14.6 s for all models.
<!-- bench results end -->

The accuracy and cost numbers are the same on every run (fixed seed 0); timings vary from run to run.

![precision-recall curves of logistic regression, random forest and XGBoost on the test part, with the no-skill line at the fraud rate](docs/img/pr_curves.png)

Made with `python -m fraud_triage.plots --data full`. The no-skill line (0.0013) sits almost on the x axis. All three curves fall steeply after about 80 percent recall: 60 of the 75 test frauds are in the top 113 to 122 alerts, 70 need 5,554 to 8,861. How to read the curve: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#the-precision-recall-curve).

What these numbers say, plainly:

- All three models rank fraud well: average precision 0.75 to 0.81 against a no-skill value of 0.0013.
- The random forest has the highest average precision (0.806 vs 0.788 for XGBoost), but XGBoost catches more fraud at the strict end (recall 0.747 vs 0.733 at 90 percent precision). With 75 test frauds, one fraud is 0.013 of recall, so these gaps are one or two frauds. The bootstrap intervals are 0.16 to 0.21 wide for average precision and 0.23 to 0.32 wide for recall at 90 percent precision, far wider than the gaps between the forest and XGBoost, and they overlap almost completely. On this split boosting is not shown to be better than a forest. Even logistic regression's interval (0.638 to 0.850) overlaps both tree models. Overlapping intervals are not a formal test of the difference (that needs a paired bootstrap on the same resamples), but they show that one test period cannot rank these models with confidence.
- Logistic regression is clearly behind on ranking, and its 0.5 cut-off is badly placed: balanced weighting pushes 1,518 test rows above 0.5, which costs 32,701 at a fee of 20, far more than flagging nothing. Picking the threshold from money fixes this (its validation choice is a score of about 0.99999, shown as 1.0000 in the bench table).
- For XGBoost, any of the thresholds cuts the cost of doing nothing (7,729.26) by more than a third.
- For XGBoost the threshold picked on validation beat the 0.5 cut-off only at a fee of 2. At fees of 5 and 20 it was worse on test than plain 0.5. For the random forest it was worse than 0.5 at all three fees (at a fee of 5: 4,709.89 vs 2,963.27, because the validation choice of 0.0265 raised 472 alerts on test). The validation part has only 57 frauds, so the cheapest point on its cost curve moves a lot from one period to the next. The gap between the validation choice and the hindsight best on test is the honest measure of this.
- The stability table shows it directly. For XGBoost at a fee of 2 the 1,000 resamples pick thresholds raising anywhere from 41 to 1,263 validation alerts (2.5 to 97.5 percentiles). At a fee of 20 the range is narrower (30 to 47 alerts) but the test cost of those choices still runs from 4,874.54 to 6,701.50.
- The smoothed choice was cheaper on test than the plain choice in 3 of the 9 model and fee cases, and in those 3 it also beat 0.5: XGBoost at fee 5 (2,993.27 vs 3,383.09 plain, 3,096.05 at 0.5), XGBoost at fee 20 (3,938.27, the hindsight best, vs 4,874.54 plain) and the random forest at fee 20 (3,821.01 vs 3,998.27). In the other 6 it cost 5 to 135 more than the plain choice. It does not rescue the random forest at fees 2 and 5: both choosers stay near a 0.026 cut-off because the whole validation period favours it, which is a shift between periods that resampling one period cannot see. One test period with 75 frauds cannot settle which chooser is better, so the pipeline and the app keep the plain choice. Why the smoothing fixes the alert count rather than the score: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#10-how-stable-is-the-cheapest-threshold).

- The rolling windows back up the model ranking but not the threshold rule. The random forest had the highest average precision in all three windows (0.809, 0.771, 0.806), XGBoost was second each time (0.788, 0.761, 0.788) and logistic regression third (0.678, 0.700, 0.745). The forest's lead over XGBoost was small every time (0.010 to 0.020), so it is a consistent but narrow edge, not a proven one.
- Every model with its validation threshold cut the cost of flagging nothing in all 27 window, model and fee cases, by 37 to 68 percent. Against the 0.5 cut-off the picture is mixed: the validation choice won 9 of 9 for logistic regression (its 0.5 cut-off is badly placed in every window), 5 of 9 for the random forest and only 2 of 9 for XGBoost. In window 2 the XGBoost choice raised 416 test alerts at fees 2 and 5 and cost 634 and 1,624 more than 0.5.
- The random forest's bad result at fees 2 and 5 in the main split (window 3) did not show up in windows 1 and 2. There its validation choice at fees 2 and 5 raised 111 to 125 test alerts (472 in window 3), and over all three fees it beat 0.5 five times out of six (it lost the sixth by 3.64). So that loss comes from one validation block (hours 33.4 to 40.3) pulling the threshold down, a change between periods rather than a property of the forest.

- With a fixed number of reviews, ranking by model score is far better than reviewing the largest transactions. The largest-amount rule caught no fraud at all at 50, 100 or 200 reviews: the biggest test fraud is 1,504.93, and 200 legit transactions in the test part are larger (the 200th largest amount is 1,578.99). The models caught 45.3 to 56.7 percent of the fraud dollars with 50 reviews and 65.9 to 69.0 percent with 100.
- At 50 reviews logistic regression caught the most dollars (4,383.29 vs 3,499.91 for the random forest), even though it has the lowest average precision. The models catch almost the same number of frauds (47 to 49); the dollar gap comes from where each one ranks a few large frauds, so with 75 frauds this ordering says little.
- Going from 100 to 200 reviews adds only 4 or 5 frauds and 41 to 268 dollars for each model, ending at 69.3 to 69.5 percent. Of the roughly 2,360 still missed at 200, 1,731.29 is two frauds (1,096.99 and 634.30) that every model ranks 476th or lower, so more reviews of the same ranking barely reach them (docs/HOW_IT_WORKS.md, section 12).

The full output is saved in [reports/benchmark.json](reports/benchmark.json). CI runs the same benchmark with the three windows on every push and pull request and appends its tables to the run's job summary page (`--summary`, which writes to `$GITHUB_STEP_SUMMARY`); it does not rewrite the README. The badge at the top links to those runs. The CI numbers are not the ones above: the runner is Linux, where XGBoost's seeded sampling gives a different fit (see [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#15-the-alert-queue-in-the-app)), and the timings come from a 4-core runner.

### Reading the cost curve

![XGBoost test cost against the number of alerts at a review fee of 5, log x axis with the score cut-off on the top axis, the 0.5 cut-off, the validation choice and the hindsight best marked](docs/img/cost_curve.png)

`python -m fraud_triage.plots --data full` saves this chart for the committed XGBoost fit at a fee of 5 (`--fee` changes it). Cost is drawn against the number of test alerts on a log axis, with the score cut-off on the top axis. The y axis runs from a bit under the cheapest point to 15 percent above flagging nothing (7,729.26): flagging all 56,962 test rows would cost 284,810 and used to squash the useful part into a flat line. The marks are the 0.5 cut-off (92 alerts, 3,096.05), the validation choice (203 alerts, 3,383.09) and the hindsight best (65 alerts, 2,963.27), the same numbers as the cost table above, and a test checks them against `reports/benchmark.json` at all three fees. The hindsight best is one alert wide: the 65th alert is a fraud of 996.27, and 64 alerts cost 3,954.54. Details in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#18-reading-the-cost-curve-chart).

### Which features drive the XGBoost score

From `python -m fraud_triage.explain --data full`: the XGBoost model fit on the train part (seed 0, the same fit as the benchmark), explained on all 56,962 test transactions (75 frauds). SHAP values are in log odds. For every test row the base value (1.6208) plus the 29 SHAP values matched the model's raw log odds score to within 1.3e-05 (float32 rounding). The full ranking is in [reports/shap_global_full.json](reports/shap_global_full.json).

| rank | feature | mean abs SHAP | share of total | mean SHAP on frauds | mean SHAP on legit |
|---|---|---|---|---|---|
| 1 | V4 | 1.4879 | 13.1% | +0.726 | -1.342 |
| 2 | V14 | 1.3761 | 12.1% | +2.493 | -1.207 |
| 3 | V12 | 1.0696 | 9.4% | +0.433 | -1.044 |
| 4 | V11 | 0.6771 | 6.0% | +0.003 | -0.649 |
| 5 | V10 | 0.6135 | 5.4% | +0.826 | -0.590 |
| 11 | Amount | 0.3134 | 2.8% | -0.137 | -0.283 |

![SHAP summary of the XGBoost model on the test part: mean absolute SHAP of all 29 features, and per transaction SHAP values of the top 10 coloured by feature value](docs/img/shap_summary.png)

- Three PCA components (V4, V14, V12) carry 34.7 percent of the total push and the top six 51.4 percent; the last one, V15, carries 1.0 percent. `Amount` is 11th.
- The global ranking is mostly about legit transactions, because 56,887 of the 56,962 rows are legit. The base value 1.6208 is a fraud probability of 0.835, since `scale_pos_weight` trained the trees on data weighted to about half fraud, so for a legit row almost every feature has to push the score down. V14 is the clearest fraud signal: on frauds it adds +2.493 on average, and in the right panel low V14 values (light dots) sit on the fraud side.
- V11 ranks 4th but averages +0.003 on frauds: it does not push frauds up, it pushes most legit rows down (-0.649 on average), which still separates the two. A high global rank does not say a feature raises fraud scores; the per-case waterfall below is the place to see what pushed a single alert up.

### Why one alert was flagged

The same run explains the highest scored test transaction, the first case an analyst would open (it is in `reports/shap_global_full.json` under `top_case`). It is a real fraud of 0.01 at hour 42.2, with a fraud probability of 0.9999 (raw score 9.2876 log odds). The top 8 of its 29 SHAP values:

| feature | value | SHAP |
|---|---|---|
| V14 | -8.761 | +3.2626 |
| V10 | -3.992 | +1.2306 |
| V4 | +3.602 | +1.0264 |
| V12 | -6.150 | +1.0257 |
| V16 | -5.146 | +0.7992 |
| V17 | -6.293 | +0.6255 |
| V7 | -4.397 | +0.3908 |
| V8 | +0.228 | -0.3277 |
| other 21 features | | -0.3663 |

![SHAP waterfall of the highest scored test transaction: bars walk from the base value 1.62 to the score 9.29 log odds, V14 adds the most](docs/img/shap_case.png)

- Base value 1.6208 + 7 pushes up (8.3609 in total) - V8 (0.3277) - the other 21 (0.3663) = 9.2876, the model's raw score for this row.
- Very low V14 alone adds 3.26 log odds, more than a third of the whole climb. Six of the seven upward pushes are V14, V10, V12, V16, V17 and V7 being far below zero; V4 is the one that is high.
- `Amount` is 27th of 29 here (+0.026): the tiny amount is not what made the model flag it. The 8 highest scored test transactions are all frauds and 6 of them are for 1.00 or less; 28 of the 75 test frauds are for 1.00 or less.
- Every bar is a PCA component, so the chart tells the analyst which hidden directions the model reacted to, not a checkable reason like a new merchant. The figure carries that note at the bottom.

### The alert queue

Below the curves the Streamlit page lists the test transactions flagged at the threshold picked on validation, highest score first, and draws the SHAP waterfall of the picked row (the top alert until one is picked). Numbers from the full data, XGBoost, seed 0, from `cost.alert_queue` on the same fit the page uses (`tests/test_app.py::test_queue_numbers_in_readme` recomputes them). That fit is committed as `reports/xgboost_full.json` because XGBoost's row and column sampling give a different model on Linux than on the macOS machine that made the README, even with seed 0; a test checks it reproduces the benchmark's XGBoost thresholds and costs:

| review fee | threshold | alerts in queue | frauds among them | share fraud |
|---|---|---|---|---|
| $2 | 0.1287 | 203 | 62 | 30.5% |
| $5 (page default) | 0.1287 | 203 | 62 | 30.5% |
| $20 | 0.9676 | 62 | 56 | 90.3% |

- The first 41 alerts are all frauds; the first false alarm is the 42nd, a legit 0.77 transaction at hour 45.1 scored 0.9972. Its waterfall looks like a fraud's: V14 +3.27, V4 +1.28, V10 +0.95. From the PCA components alone the model cannot tell it apart, and neither can the chart.
- The top of the queue is the same transaction as the waterfall above (test row 15548); a full data test checks that.

### The daily alert budget in the page

The sidebar has a second slider, reviews per day (10 to 1,000 in steps of 10, default 100). Under the cost numbers the page shows the fraud dollars caught on test when the team reviews that many of the highest XGBoost scores each day, the dollars caught by reviewing that many of the largest amounts instead, and the test part's total fraud amount, which neither can pass. The fee and the threshold play no part here; it answers "what does this staffing level buy". Numbers from the full data with the committed XGBoost fit the page uses (`tests/test_app.py::test_budget_numbers_in_readme` recomputes them):

| reviews a day | XGBoost ranking | largest amounts |
|---|---|---|
| 10 | 10 frauds, $144.37 (1.9%) | 0 frauds, $0.00 (0.0%) |
| 50 | 47 frauds, $3,787.83 (49.0%) | 0 frauds, $0.00 (0.0%) |
| 100 (page default) | 58 frauds, $5,093.21 (65.9%) | 0 frauds, $0.00 (0.0%) |
| 200 | 62 frauds, $5,361.17 (69.4%) | 0 frauds, $0.00 (0.0%) |
| 500 | 65 frauds, $6,010.53 (77.8%) | 2 frauds, $2,601.92 (33.7%) |
| 1,000 | 66 frauds, $6,013.67 (77.8%) | 3 frauds, $3,598.19 (46.6%) |

(percent = share of the $7,729.26 test fraud amount; 75 test frauds)

- The 10 highest scores are all frauds but only $144.37: the model is surest about tiny frauds. The next 40 reviews add $3,643.46.
- On the slider the largest-amount rule first catches a fraud at 220 a day (the $1,504.93 fraud is the 219th largest test transaction).
- From 500 to 1,000 the model adds one fraud of $3.14. The amount rule keeps gaining as the budget reaches the larger frauds, but at 1,000 it is still $2,415.48 behind.
- The test part is hours 40.3 to 48.0, all of day 1, so a "daily" budget here is spent on 7.7 hours of transactions. The page says so under the metrics.
- On a fresh clone without the full file the page runs on the extract, whose test part keeps all 75 frauds but only 1,134 legit rows. There the largest-amount rule catches more dollars than the model at most slider positions (57 of the 100 here, for example 10 to 50 and 120 to 630 a day), because large legit rows are rare in it. That says nothing about the real data.

## How to run

Python 3.11.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

python scripts/fetch_data.py                   # downloads about 70 MB from OpenML, checks the counts
pytest -q                                      # tests use the committed extract, the full_data ones run when the file is present
python -m fraud_triage.pipeline --data full    # writes reports/results_full.json, test scores for each model and reports/app_full/ for the page
python -m fraud_triage.bench --data full --windows 3   # prints the tables above
python -m fraud_triage.bench --data extract --summary out.md   # also appends the tables to out.md (on CI no path, so the job summary)
python -m fraud_triage.plots --data full       # saves docs/img/pr_curves.png and docs/img/cost_curve.png (fee 5)
python -m fraud_triage.explain --data full     # saves docs/img/shap_summary.png, docs/img/shap_case.png and reports/shap_global_full.json
python scripts/save_model.py                   # refits the seed 0 XGBoost and saves reports/xgboost_full.json for the page
streamlit run app/app.py                       # the page in the GIF and screenshot, loads reports/app_full/ if its checksum matches
```

On macOS XGBoost needs the OpenMP runtime (`brew install libomp`). On Linux it is already there.

The full page screenshot and the GIF were taken with `python scripts/screenshot.py http://localhost:8501 docs/img/app_full.png docs/img/app_demo.gif` while the app was running (needs `pip install -r requirements-dev.txt` and a local Chrome). The script drives headless Chrome with Playwright: it grows the window to the page height for the PNG, then presses the arrow key on the fee slider, clicks the selection box of the 10th queue row and scrolls to the waterfall, saving a frame after each rerun finishes. The frames are shrunk to 900 px wide and share one 256 colour palette.

## Limitations

- `V1` to `V28` are anonymised PCA components. A model explanation can say which component pushed a score up, but not a business reason such as "new merchant". The SHAP ranking is for one XGBoost fit (seed 0) on one test period and has no intervals; SHAP shows what the model uses, not what causes fraud. The queue in the Streamlit page shows the true label next to each alert; a real analyst would not have it until after review.
- Two days of data from 2013, one card issuer's customers in Europe. The test part has 75 frauds, so every number above has wide uncertainty. Intervals are given for average precision and recall at 90 percent precision; the cost numbers have no intervals, only the spread of the test cost over resampled validation choices. The bootstrap resamples rows of one fixed test period, so it measures sampling noise within those hours, not drift to a later period.
- The cost model is simple: a flagged fraud is assumed to be fully stopped, a missed fraud costs its full amount, and every review costs the same fee. Chargeback fees, customer friction from false alarms and partial recovery are left out.
- The currency of `Amount` is not stated by the dataset authors; it is shown as dollars only for readability.
- The three models use fixed settings (no hyperparameter search), so the comparison is between reasonable defaults, not tuned models.
- The Streamlit page draws the precision-recall curves of all three models, but its cost curve and headline costs are for XGBoost only. It loads `reports/app_full/` when its data checksum matches; without that folder (a fresh clone, CI) it still trains logistic regression and the random forest each time it starts (fit times are in Results). The folder is not checked against library versions: after an XGBoost or pandas upgrade, rerun the pipeline.
- The threshold chosen on validation is not stable (see the stability table in Results). The smoothed choice helped in 3 of 9 cases on the main test period; the rolling windows report only the plain choice.
- The cost chart clips its axes on purpose: cut-offs dearer than 15 percent above flagging nothing are off the top, flagging nothing itself is the dotted line rather than a point (0 alerts has no place on a log axis), and the hindsight best is only known after the test labels are in.
- The test part covers hours 40.3 to 48.0, which is all inside day 1, so a budget of N per day is spent on 7.7 hours of transactions. A team that reviews N cases over a full 24 hours would see about three times as many transactions per review slot, so the shares above are likely higher than a real daily budget of the same size would give. The budget comparison has no intervals and is not repeated on the rolling windows.
- The rolling windows share data: window k's test block is window k + 1's validation block, and the training parts overlap, so the three windows are not independent samples. Window 1 trains on only 56,959 rows (157 frauds). The windows have no bootstrap intervals.

## What I learned

- With fraud at 0.0013 of the test rows, the headline ranking can be noise. The random forest had the highest average precision (0.806) and XGBoost was next (0.788), but their 95 percent intervals, 0.722 to 0.884 and 0.699 to 0.869, overlap almost completely. The test part has 75 frauds and validation 57, so I now give the interval before the ranking and do not call the forest the better model.
- A threshold picked from money is only as good as the validation part's view of the cost curve. Over 1,000 resamples of the 57 validation frauds, the cheapest XGBoost threshold at a fee of 2 raised anywhere from 41 to 1,263 validation alerts. On test, that choice beat the 0.5 cut-off only at a fee of 2 (2,774.09 against 2,820.05) and lost at a fee of 5 (3,383.09 against 3,096.05). The clear win was logistic regression: class weighting put 1,518 test rows above 0.5, which cost 32,701.30 at a fee of 20, against 4,345.97 at its validation choice and 7,729.26 for flagging nothing. Picking the threshold from cost mostly guards against a badly placed default. It does not fine-tune a good one.
- When the number of reviews is fixed, the ranking matters more than the exact cut-off. At 100 reviews, the XGBoost ranking caught 5,093.21 of the 7,729.26 test fraud dollars. Reviewing the largest amounts caught 0.00, because none of the 200 largest test transactions is a fraud.
- SHAP on PCA features explains the model, not the fraud. The values are exact and add up to the score, but they name `V1` to `V28`, which have no business meaning. A false alarm's waterfall was led by the same components as a real fraud's, so the waterfall can show what the model reacts to but cannot tell an analyst whether to block the card ([docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#14-why-was-this-one-case-flagged-the-shap-waterfall)).

## Next steps

- Calibration. Class weighting turns the scores into rankings rather than probabilities: logistic regression's 0.5 cut-off flagged 1,518 test rows with a precision of 0.0441. Fitting isotonic or Platt scaling on the validation part and checking it with a reliability curve and the Brier score would let the rule flag a transaction when its fraud probability times its amount exceeds the review fee. That is a cut-off per transaction instead of one score for all of them.
- Chargeback costs. The cost model counts a missed fraud as exactly its amount and an alert as a flat fee of 2, 5 or 20. Next is to add a chargeback fee for each missed fraud, a cost for the customers bothered by false alarms, and partial recovery, then check whether the validation choice and the gap to 0.5 change.
- Drift checks. Across the three rolling windows the test fraud rate moved from 0.0021 to 0.0010 to 0.0013, and logistic regression's average precision rose from 0.678 to 0.745. A population stability index per feature and a check of the score distribution between training and each later block would show a shift like this before the labels arrive, and could trigger a refit.
