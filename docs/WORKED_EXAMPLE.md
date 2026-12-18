# Worked example: the whole method on 30 transactions

This note runs the method from start to end on a table small enough to check with a pencil: split by time, pick the alert cut-off from money on validation, freeze it, then judge it on test. The real run does the same steps on 284,807 rows; here every step fits on one screen.

The scores below are made up for the example. They play the part of a trained model's output, because a model fit cannot be checked by hand. Everything after the scores is what the code does. `tests/test_worked_example.py` reads the two row tables from this file, runs `time_split`, `cost_curve`, `best_threshold`, `cost_at` and `average_precision` on them, and fails if any number in the cost tables below differs from what the code returns.

## Step 1: split by time

There are 30 transactions with `Time` 0, 1, 2, ..., 29 (seconds). `time_split` keeps the order and cuts at 60 and 80 percent of the rows:

- validation starts at the time of row int(30 x 0.6) = 18 of the sorted times, which is `Time` 18
- test starts at row int(30 x 0.8) = 24, which is `Time` 24

So train is `Time` 0 to 17 (18 rows), validation is 18 to 23 (6 rows) and test is 24 to 29 (6 rows). The model learns only from the past and is judged on the future, as it would be in production. The 18 training rows are not listed: with the scores given, nothing below depends on them.

Validation rows:

| Time | fraud | amount | score |
|---|---|---|---|
| 18 | 1 | 120 | 0.92 |
| 19 | 0 | 30 | 0.71 |
| 20 | 0 | 15 | 0.55 |
| 21 | 1 | 60 | 0.40 |
| 22 | 0 | 80 | 0.22 |
| 23 | 0 | 10 | 0.05 |

Test rows:

| Time | fraud | amount | score |
|---|---|---|---|
| 24 | 0 | 45 | 0.88 |
| 25 | 1 | 200 | 0.62 |
| 26 | 1 | 35 | 0.47 |
| 27 | 0 | 12 | 0.43 |
| 28 | 1 | 90 | 0.30 |
| 29 | 0 | 25 | 0.08 |

## Step 2: the cost of a cut-off

A transaction with a score at or above the cut-off becomes an alert. The cost of a cut-off is

```
cost = amount of every fraud that got no alert  (missed fraud)
     + fee x number of alerts                   (review work)
```

The fee here is 5 per alert. A fraud that is caught costs only its review; a legit transaction that is flagged costs its review too.

## Step 3: pick the cut-off on validation

`cost_curve` tries every distinct score as the cut-off, highest first, plus "flag nothing". Validation has two frauds worth 120 + 60 = 180.

| cut-off | alerts | missed fraud | review cost | total |
|---|---|---|---|---|
| flag nothing | 0 | 180 | 0 | 180 |
| 0.92 | 1 | 60 | 5 | 65 |
| 0.71 | 2 | 60 | 10 | 70 |
| 0.55 | 3 | 60 | 15 | 75 |
| 0.40 | 4 | 0 | 20 | 20 |
| 0.22 | 5 | 0 | 25 | 25 |
| 0.05 | 6 | 0 | 30 | 30 |

Row 0.40 by hand: the four scores 0.92, 0.71, 0.55 and 0.40 are flagged, both frauds are among them, so nothing is missed and the cost is 4 x 5 = 20. That is the cheapest row, so `best_threshold` picks 0.40. The usual 0.5 cut-off would have flagged three rows, missed the 60 fraud and cost 60 + 15 = 75 on validation.

The cut-off 0.40 is now frozen. The test labels are not looked at until here.

## Step 4: judge the frozen cut-off on test

Test has three frauds worth 200 + 35 + 90 = 325.

| rule | cut-off | alerts | caught frauds | missed fraud | review cost | total | precision | recall |
|---|---|---|---|---|---|---|---|---|
| flag nothing | none | 0 | 0 | 325 | 0 | 325 | undefined | 0.0000 |
| default cut-off | 0.5 | 2 | 1 | 125 | 10 | 135 | 0.5000 | 0.3333 |
| chosen on validation | 0.40 | 4 | 2 | 90 | 20 | 110 | 0.5000 | 0.6667 |
| cheapest on test (hindsight) | 0.30 | 5 | 3 | 0 | 25 | 25 | 0.6000 | 1.0000 |

The validation row by hand: scores 0.88, 0.62, 0.47 and 0.43 are at or above 0.40, so there are 4 alerts. Two of them (200 and 35) are fraud, so precision is 2 / 4 = 0.5000 and recall is 2 / 3 = 0.6667. The 90 fraud at 0.30 is missed, so the cost is 90 + 4 x 5 = 110.

The 0.5 row: only 0.88 and 0.62 are flagged, one of them fraud, so precision 1 / 2 and recall 1 / 3; the 35 and 90 frauds are missed, 125 + 2 x 5 = 135.

What the table says:

- The frozen choice beat 0.5 on test (110 against 135) and both beat flagging nothing (325).
- It was still far from the hindsight best (25), which needed the cut-off at 0.30 to reach the 90 fraud. Nobody could have picked 0.30 from validation: no validation fraud scored that low. With two validation frauds the chosen cut-off is a guess, which is the same problem the real data has with 57 validation frauds (docs/HOW_IT_WORKS.md, sections 9 and 10).
- Both 0.5 and 0.40 have precision 0.5000, but 0.40 has double the recall. Its two extra alerts were one fraud of 35 and one false alarm, and catching the 35 fraud for 10 in fees was worth it.

## Step 5: average precision on test

Average precision looks at the ranking, not at one cut-off. Sort test by score: legit, fraud, fraud, legit, fraud, legit. Write down the precision each time a fraud is reached:

- 1st fraud at rank 2: 1 / 2 = 0.5000
- 2nd fraud at rank 3: 2 / 3 = 0.6667
- 3rd fraud at rank 5: 3 / 5 = 0.6000

Average precision is (0.5000 + 0.6667 + 0.6000) / 3 = 0.5889. A random ranking would get the fraud rate, 3 / 6 = 0.5000 (the no-skill line). These rates are far above the real 0.0013, because a toy table with almost no fraud would have nothing to check; on the real test part the gap between the models (0.75 to 0.81) and no skill (0.0013) is much wider.

## Step 6: change the fee

At a fee of 20 the validation curve becomes 180, 80, 100, 120, 80, 100, 120 for the same seven rows. Cut-offs 0.92 and 0.40 tie at 80. `best_threshold` keeps the higher cut-off on a tie, because the same money with fewer alerts means less work for the team, so it picks 0.92. On test no score reaches 0.92, so the frozen rule raises 0 alerts and costs the full 325. A dearer review fee pushes the choice toward fewer alerts, and with this few validation rows it can push it all the way to flagging nothing.

## What this leaves out

- How the scores are made. The real models (class-weighted logistic regression, random forest, XGBoost) are in docs/HOW_IT_WORKS.md, sections 5 and 6.
- Bootstrap intervals and the smoothed cut-off. Both resample the rows 1,000 times, which is not a pencil job; docs/HOW_IT_WORKS.md, sections 7 and 10 explain them with their own small examples.
- The daily review budget and SHAP: docs/HOW_IT_WORKS.md, sections 12 to 14.

The same method on the real data, with the real numbers: [PRECISION_RECALL.md](PRECISION_RECALL.md).
