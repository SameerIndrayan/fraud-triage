# fraud-triage

Scores card transactions for fraud with XGBoost and picks the alert threshold from money instead of from a default 0.5 cut-off. Built on the public ULB credit card fraud data (284,807 transactions, 492 frauds).

This is the foundation release. The plan for the rest (model comparison, bootstrap intervals, daily alert budget, SHAP charts per case) is in [docs/ROADMAP.md](docs/ROADMAP.md).

![streamlit page with the review fee slider, headline costs and the test cost curve](docs/img/app_cost_curve.png)

## Problem

A fraud team can only review so many alerts, and only about 0.17 percent of transactions are fraud. Accuracy is useless at that rate (flagging nothing is 99.8 percent accurate), and the 0.5 cut-off a classifier ships with has no link to what a missed fraud or a wasted review costs. A missed 900 dollar fraud costs far more than one analyst review.

## Approach

1. Split the two days of transactions by time: the first 60 percent of rows for training, the next 20 percent for validation, the last 20 percent for test. Nothing is shuffled, so the model is always tested on transactions that happened after the ones it learned from.
2. Train XGBoost with `scale_pos_weight` set to the legit-to-fraud ratio of the training part, so the rare class is not ignored. `Time` is not used as a feature.
3. Judge the ranking with precision-recall measures (average precision, recall at 90 percent precision, precision at 80 percent recall), compared with the no-skill line, which equals the fraud rate.
4. Put a price on each threshold: cost = sum of the amounts of frauds that were not flagged + review fee x number of alerts. The cheapest threshold is found on validation only, then applied unchanged to test and compared with the 0.5 cut-off and with flagging nothing.

How each step works, in more detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). Data source and licence: [docs/DATA.md](docs/DATA.md).

## Architecture

```mermaid
flowchart LR
    A[OpenML 1597 parquet] -->|scripts/fetch_data.py| B[data.py<br/>download, count checks]
    B --> X[data/extract<br/>committed test extract]
    B --> C[split.py<br/>time ordered 60/20/20]
    C --> D[models.py<br/>XGBoost, scale_pos_weight]
    D --> E[evaluate.py<br/>average precision, recall at precision]
    D --> F[cost.py<br/>cost curve, cheapest threshold on validation]
    E --> G[pipeline.py / bench.py<br/>test report, timings]
    F --> G
    F --> H[app/app.py<br/>Streamlit page]
```

| module | job |
|---|---|
| `src/fraud_triage/data.py` | download the parquet file, check 284,807 rows and 492 frauds, load the extract |
| `src/fraud_triage/split.py` | time ordered train / validation / test split, tied timestamps stay in one part |
| `src/fraud_triage/models.py` | class weighted XGBoost |
| `src/fraud_triage/evaluate.py` | precision-recall measures |
| `src/fraud_triage/cost.py` | cost of a threshold, cost curve, cheapest threshold with a tie rule |
| `src/fraud_triage/pipeline.py` | thin end-to-end run that writes `reports/results_*.json` |
| `src/fraud_triage/bench.py` | benchmark: test metrics, costs at three fees, timings |
| `app/app.py` | Streamlit page |

## Results

Produced by:

```
python scripts/fetch_data.py
python -m fraud_triage.bench --data full --save
```

Full data, test part = last 20 percent of the timeline: 56,962 transactions, 75 frauds, 7,729.26 in fraud amount.

| measure (XGBoost, test part) | value |
|---|---|
| average precision (PR-AUC) | 0.7882 |
| no-skill average precision (fraud rate) | 0.0013 |
| recall at 90% precision | 0.7467 |
| precision at 80% recall | 0.5310 |

| review fee | threshold (chosen on val) | test alerts | frauds caught | test cost at chosen | cost at 0.5 | cost flagging nothing | hindsight best on test (threshold) |
|---|---|---|---|---|---|---|---|
| 2 | 0.1287 | 203 | 62/75 | 2774.09 | 2820.05 | 7729.26 | 2670.73 (0.0372) |
| 5 | 0.1287 | 203 | 62/75 | 3383.09 | 3096.05 | 7729.26 | 2963.27 (0.9095) |
| 20 | 0.9676 | 62 | 56/75 | 4874.54 | 4476.05 | 7729.26 | 3938.27 (0.9095) |

Timings on a Mac (Darwin arm64, Python 3.11.16): fitting XGBoost on the 170,882 training rows took 2.27 s, scoring the 56,962 test rows took 0.009 s. Timings vary from run to run; these are from the run saved in reports/benchmark.json. The accuracy and cost numbers are the same on every run (fixed seed).

What these numbers say, plainly:

- The model ranks fraud well: average precision 0.79 against a no-skill value of 0.0013.
- Any of the thresholds cuts the cost of doing nothing (7,729.26) by more than half.
- The threshold picked on validation beat the 0.5 cut-off only at a fee of 2. At fees of 5 and 20 it was worse on test than plain 0.5. The validation part has only 57 frauds, so the cheapest point on its cost curve moves a lot from one period to the next. The gap between the validation choice and the hindsight best on test is the honest measure of this, and making the choice more stable is the next piece of work (see the roadmap).

The full output is saved in [reports/benchmark.json](reports/benchmark.json). CI runs the same benchmark on every push.

## How to run

Python 3.11.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

python scripts/fetch_data.py                   # downloads about 70 MB from OpenML, checks the counts
pytest -q                                      # tests use the committed extract, the full_data ones run when the file is present
python -m fraud_triage.pipeline --data full    # writes reports/results_full.json and test scores
python -m fraud_triage.bench --data full       # prints the tables above
streamlit run app/app.py                       # the page in the screenshot
```

On macOS XGBoost needs the OpenMP runtime (`brew install libomp`). On Linux it is already there.

The screenshot was taken with `python scripts/screenshot.py http://localhost:8501 docs/img/app_cost_curve.png` while the app was running (needs `pip install -r requirements-dev.txt` and a local Chrome).

## Limitations

- `V1` to `V28` are anonymised PCA components. A model explanation can say which component pushed a score up, but not a business reason such as "new merchant".
- Two days of data from 2013, one card issuer's customers in Europe. The test part has 75 frauds, so every number above has wide uncertainty; bootstrap intervals are not in this release yet.
- The cost model is simple: a flagged fraud is assumed to be fully stopped, a missed fraud costs its full amount, and every review costs the same fee. Chargeback fees, customer friction from false alarms and partial recovery are left out.
- The currency of `Amount` is not stated by the dataset authors; it is shown as dollars only for readability.
- Only one model so far; the logistic regression and random forest baselines are planned.
- The threshold chosen on validation was not stable at fees of 5 and 20 (see Results).
