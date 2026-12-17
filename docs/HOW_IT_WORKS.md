# How it works

This walks through the project the way you would explain it in a data science class. Numbers quoted here come from `python -m fraud_triage.bench --data full` (saved in `reports/benchmark.json`).

## 1. The data

284,807 card transactions over two days, 492 of them fraud. That is 0.17 percent. The columns are `Time` (seconds since the first transaction), `Amount`, the label `Class`, and 28 columns `V1` to `V28` that the bank produced with PCA so the original features stay secret. See [DATA.md](DATA.md).

## 2. Why accuracy is the wrong score

If a model says "not fraud" for every transaction it is right 99.83 percent of the time and catches nothing. With a rare positive class you need measures that only look at the positives and the alerts:

- **Precision**: of the transactions we flagged, what share were fraud. Low precision means analysts waste time on false alarms.
- **Recall**: of all the frauds, what share did we flag. Low recall means fraud gets through.

Moving the threshold trades one for the other. A precision-recall curve draws every possible trade.

## 3. Average precision (PR-AUC)

Sort transactions by score, highest first. Each time you reach a fraud, write down the precision at that point. Average those precisions over all frauds. That is average precision.

Small example (it is a test in `tests/test_evaluate.py`): six transactions, frauds at ranks 1, 3 and 4. Precision at those ranks is 1/1, 2/3 and 3/4, so average precision = (1 + 0.667 + 0.75) / 3 = 0.806.

A model that guesses at random gets average precision equal to the fraud rate, so on the test part the no-skill line is 0.0013. The XGBoost model gets 0.7882.

Two more numbers people ask for:

- **Recall at 90 percent precision**: the most fraud you can catch while keeping 9 in 10 alerts real. Here 0.7467, so 56 of the 75 test frauds.
- **Precision at 80 percent recall**: if you insist on catching 80 percent of fraud, how clean are the alerts. Here 0.5310, about one real fraud per two alerts.

## 4. Splitting by time

In production a model is trained on the past and used on the future. Shuffling rows before splitting would let the model see transactions from the same hour as the test rows, which makes results look better than they will be. So `split.py` sorts by `Time` and cuts at 60 and 80 percent of the rows: train (170,882 rows, 360 frauds), validation (56,963 rows, 57 frauds), test (56,962 rows, 75 frauds). If several rows share the timestamp at a cut point, they all go to the later part, so no timestamp is split across two parts.

`Time` itself is not a model feature: every test row has a larger `Time` than any training row, so the model could only extrapolate.

## 5. Handling the imbalance

XGBoost minimises log loss summed over rows. With about 474 legit rows per fraud in the training part, the frauds barely move that sum. `scale_pos_weight` multiplies the loss of each fraud row by the legit-to-fraud ratio of the training part (170,522 / 360, about 474), so both classes carry about the same total weight. This changes the scale of the scores (they are no longer calibrated probabilities), which is one more reason not to trust the 0.5 cut-off.

## 6. Picking the threshold from money

For a threshold t, every transaction with score at or above t becomes an alert.

```
cost(t) = sum of amounts of frauds with score < t   (missed fraud)
        + fee x number of alerts                    (review work)
```

Hand example (it is a test in `tests/test_cost.py`): eight transactions with scores 0.95 to 0.10, frauds of 100, 20, 300 and 40. At t = 0.5 with a fee of 5, four rows are flagged, the frauds of 100 and 20 are caught, 300 and 40 are missed, so cost = 340 + 4 x 5 = 360.

`cost_curve` computes this for every distinct score at once: sort by score, take a running sum of fraud amounts, and read off the cost at the end of each group of equal scores. "Flag nothing" is included as threshold infinity. `best_threshold` takes the cheapest point; if two thresholds cost the same it keeps the higher one, because fewer alerts means less work for the same money.

The threshold is chosen on validation and then frozen. Test is only used to report what that frozen choice would have cost. The "hindsight best on test" column is the cheapest threshold you could have picked if you had seen the test labels; nobody can do that in practice, it only shows how far off the validation choice was.

## 7. Reading the result honestly

On test, every threshold beats doing nothing (7,729.26 of fraud). But the threshold chosen on validation beat 0.5 only at a fee of 2; at fees of 5 and 20 it cost more than 0.5. Validation has only 57 frauds, and a handful of large frauds landing just above or below a cut-off can move its cost curve a lot. This is a real finding, not a bug: with so few positives, a single cost-optimal point is noisy. Planned fixes are in the roadmap (bootstrap intervals for the cost, smoothing the curve, choosing on a longer window).
