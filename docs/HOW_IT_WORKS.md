# How it works

This walks through the project the way you would explain it in a data science class. Numbers quoted here come from `python -m fraud_triage.bench --data full --windows 3 --save --readme`, one run that writes `reports/benchmark.json` and the README Results tables together. A test (`tests/test_readme_results.py`) rebuilds the README tables from the json and fails if a single number differs, so nobody can edit a result by hand without it being caught.

To see the core steps on a table you can check with a pencil first (split by time, pick the cut-off on validation, judge it on test, average precision), read [WORKED_EXAMPLE.md](WORKED_EXAMPLE.md).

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

A model that guesses at random gets average precision equal to the fraud rate, so on the test part the no-skill line is 0.0013. XGBoost gets 0.7882, the random forest 0.8062 and logistic regression 0.7451 (section 6 explains the three models).

Two more numbers people ask for:

- **Recall at 90 percent precision**: the most fraud you can catch while keeping 9 in 10 alerts real. Here 0.7467, so 56 of the 75 test frauds.
- **Precision at 80 percent recall**: if you insist on catching 80 percent of fraud, how clean are the alerts. Here 0.5310, about one real fraud per two alerts.

A shorter write-up of precision, recall, average precision, the no-skill line and the cost trade-off, with XGBoost's alerts, frauds, precision and recall at the 0.5 cut-off, the validation choice and the hindsight best worked through by hand, is in [PRECISION_RECALL.md](PRECISION_RECALL.md). Every cost row in `reports/benchmark.json` now stores `precision` and `recall` next to the counts, so that write-up only quotes the file.

### The precision-recall curve

![precision-recall curves of the three models on the test part](img/pr_curves.png)

Each line is one model. Start at the top-scored transaction and move the threshold down one distinct score at a time. At each step count the alerts and the frauds among them, then plot recall (frauds flagged / 75) on the x axis against precision (frauds flagged / alerts) on the y axis. The line is drawn as steps because precision only changes when the threshold crosses a transaction. Average precision is the area under this step line.

Hand example (a test in `tests/test_plots.py`): four rows with scores 0.9, 0.8, 0.3, 0.1 and frauds at 0.9 and 0.1. Cutting at 0.9 gives 1 alert, 1 fraud: recall 1/2, precision 1. At 0.8: 2 alerts, 1 fraud, precision 1/2. At 0.3: precision 1/3. At 0.1: all 4 rows, both frauds, recall 1 and precision 1/2. Average precision = 1/2 x 1 + 1/2 x 1/2 = 0.75.

The dashed no-skill line is flat at the fraud rate (0.0013 on the test part). A model that ranks at random has, at any threshold, the same share of fraud among its alerts as in the whole data. On this picture it sits almost on the x axis, which is the point: all three models are far above it. The tests check that the figure has one line per model plus this line and that its height equals the fraud rate.

What the picture adds to the table: the two tree models put a real fraud at the very top and keep precision at 0.97 or more up to 60 percent recall (XGBoost) and 67 percent (random forest). Logistic regression's top two alerts are one fraud and one legit row, so its line starts at precision 0.5. All three fall steeply after about 80 percent recall. Counting down the ranked test rows, 60 of the 75 frauds are caught within the top 113 to 122 alerts, but 70 frauds need 5,554 to 8,861 alerts, depending on the model.

`python -m fraud_triage.plots --data full` trains the three models and saves this figure. The Streamlit page draws the same figure next to the cost curve.

## 4. Splitting by time

In production a model is trained on the past and used on the future. Shuffling rows before splitting would let the model see transactions from the same hour as the test rows, which makes results look better than they will be. So `split.py` sorts by `Time` and cuts at 60 and 80 percent of the rows: train (170,882 rows, 360 frauds), validation (56,963 rows, 57 frauds), test (56,962 rows, 75 frauds). If several rows share the timestamp at a cut point, they all go to the later part, so no timestamp is split across two parts.

`Time` itself is not a model feature: every test row has a larger `Time` than any training row, so the model could only extrapolate.

## 5. Handling the imbalance

XGBoost minimises log loss summed over rows. With about 474 legit rows per fraud in the training part, the frauds barely move that sum. `scale_pos_weight` multiplies the loss of each fraud row by the legit-to-fraud ratio of the training part (170,522 / 360, about 474), so both classes carry about the same total weight. This changes the scale of the scores (they are no longer calibrated probabilities), which is one more reason not to trust the 0.5 cut-off.

## 6. Three models, same split

One XGBoost number cannot tell you whether boosting is worth it, so `models.py` also builds two baselines, and `pipeline.py` and `bench.py` train all three on exactly the same training rows with the same seed:

- **Logistic regression**: a straight-line score on the 29 features. The features are first standardised (mean 0, standard deviation 1) because `Amount` is in dollars while the `V` columns have their own scales, and the penalty that stops the weights from growing treats every weight the same. `class_weight='balanced'` gives each row the weight n / (2 x rows of its class). On the training part that is 170,882 / (2 x 360) = 237.3 for a fraud and 170,882 / (2 x 170,522) = 0.501 for a legit row. Their ratio is about 474, the same balance as XGBoost's `scale_pos_weight`.
- **Random forest**: 300 decision trees, each grown on a bootstrap sample of the rows, and the score is the average vote. `class_weight='balanced_subsample'` recomputes the balanced weights inside each tree's own bootstrap sample, because the number of frauds drawn changes from tree to tree. Leaves must hold at least 5 rows, otherwise one heavily weighted fraud could sit alone in a leaf and the forest would memorise it.
- **XGBoost**: trees built one after another, each fixing the errors of the ones before (section 5).

Results on the test part:

| model | average precision | recall at 90% precision | precision at 80% recall |
|---|---|---|---|
| logistic regression | 0.7451 | 0.6800 | 0.4918 |
| random forest | 0.8062 | 0.7333 | 0.5042 |
| XGBoost | 0.7882 | 0.7467 | 0.5310 |

How to read this: the two tree models score higher than the straight line, which hints that the fraud pattern in the `V` columns is not purely linear. Between the forest and XGBoost the gaps are about one or two of the 75 test frauds (one fraud is 1/75 = 0.013 of recall), so on this split boosting is not clearly better. Section 7 puts a number on that noise.

Weighting also moves the scores. With balanced weights, logistic regression puts 1,518 test rows above 0.5. At a fee of 20 those alerts cost 30,360 in review work alone, so the 0.5 cut-off costs 32,701, more than the 7,729 of flagging nothing. The money-based threshold in section 8 does not have this problem because it never looks at 0.5.

## 7. How sure are these numbers? Bootstrap intervals

With 75 frauds in the test part, a few frauds ranked a little higher or lower would change average precision noticeably. The bootstrap estimates how much, without new data:

1. Make a new test set of the same size by drawing rows from the real test part at random, with replacement (some rows appear twice, some not at all).
2. Compute the metric on it.
3. Repeat 1,000 times. The 2.5th and 97.5th percentiles of the 1,000 values are the 95 percent interval.

The draw is stratified: the 75 frauds are drawn from the frauds and the 56,887 legit rows from the legit rows. A plain draw would give some resamples 65 frauds and others 85, and with an extreme draw of almost none the metric would be meaningless. Keeping the count fixed also matches how the test part was made: its fraud count is a fact of the period, not the thing we are unsure about.

`evaluate.bootstrap_ci(y, score, metric, n=1000, seed=0)` does this. The percentile uses numpy's default linear interpolation: with 40 resamples the 25th percentile sits at position 0.25 x 39 = 9.75 in the sorted list, so it is the value at index 9 plus 0.75 of the step to index 10. A test in `tests/test_evaluate.py` builds a case with two frauds scored 0 and 1, counts the resample values for seed 7 (ten 0s, eighteen 0.5s, twelve 1s) and checks this by hand: 0 + 0.75 x 0.5 = 0.375. Another test checks that a perfect ranker (every fraud above every legit row) gets the interval [1, 1], since every resample is still perfectly ranked.

Results on the test part, 1,000 resamples, seed 0:

| model | average precision | 95% interval | recall at 90% precision | 95% interval |
|---|---|---|---|---|
| logistic regression | 0.7451 | 0.638 to 0.850 | 0.6800 | 0.560 to 0.787 |
| random forest | 0.8062 | 0.722 to 0.884 | 0.7333 | 0.613 to 0.840 |
| XGBoost | 0.7882 | 0.699 to 0.869 | 0.7467 | 0.520 to 0.840 |

The average precision intervals are 0.16 to 0.21 wide and all three overlap. The gap between the forest and XGBoost (0.018) is small next to that width, so this test period cannot say which of the two is better. Recall at 90 percent precision is even noisier because it depends on where a single cut-off falls: XGBoost's interval runs from 0.52 to 0.84, that is from 39 to 63 of 75 frauds.

Two limits: overlapping intervals are not a formal test of a difference (a paired bootstrap, where both models are scored on the same resamples, would be), and the bootstrap only resamples rows from these same hours, so it says nothing about how the models would do next month.

## 8. Picking the threshold from money

For a threshold t, every transaction with score at or above t becomes an alert.

```
cost(t) = sum of amounts of frauds with score < t   (missed fraud)
        + fee x number of alerts                    (review work)
```

Hand example (it is a test in `tests/test_cost.py`): eight transactions with scores 0.95 to 0.10, frauds of 100, 20, 300 and 40. At t = 0.5 with a fee of 5, four rows are flagged, the frauds of 100 and 20 are caught, 300 and 40 are missed, so cost = 340 + 4 x 5 = 360.

`cost_curve` computes this for every distinct score at once: sort by score, take a running sum of fraud amounts, and read off the cost at the end of each group of equal scores. "Flag nothing" is included as threshold infinity. `best_threshold` takes the cheapest point; if two thresholds cost the same it keeps the higher one, because fewer alerts means less work for the same money.

The threshold is chosen on validation and then frozen. Test is only used to report what that frozen choice would have cost. The "hindsight best on test" column is the cheapest threshold you could have picked if you had seen the test labels; nobody can do that in practice, it only shows how far off the validation choice was.

## 9. Reading the result honestly

For XGBoost, every threshold in the bench table beats doing nothing on test (7,729.26 of fraud); for logistic regression the 0.5 cut-off does not (section 6). But for XGBoost the threshold chosen on validation beat 0.5 only at a fee of 2; at fees of 5 and 20 it cost more than 0.5. For the random forest it cost more than 0.5 at all three fees. Validation has only 57 frauds, and a handful of large frauds landing just above or below a cut-off can move its cost curve a lot. This is a real finding, not a bug: with so few positives, a single cost-optimal point is noisy. Section 10 measures how noisy and tries a smoothed choice.

## 10. How stable is the cheapest threshold?

### Measuring the spread

`cost.threshold_bootstrap(y, score, amount, fee, n=1000, seed=0, test=...)` resamples the validation rows the same stratified way as section 7 (57 frauds drawn from the frauds, the legit rows from the legit rows), finds the cheapest threshold on each resample with the same tie rule as `best_threshold`, and applies each of those thresholds to test. If the threshold were a stable property of the model, almost every resample would pick about the same cut-off and the test costs would be close together.

It does not need to rebuild 1,000 data sets: a resample is just a count of how many times each row was drawn, so the cost curve becomes a running sum of count x fraud amount and count x 1 over rows sorted by score. A test checks that this gives exactly the threshold `best_threshold` finds on the explicitly resampled rows.

### Why "minimise the mean bootstrap cost" needs care

The first idea is: for every threshold t, average its cost over the resamples, and pick the t with the lowest average. That does nothing. The cost at a fixed t is a sum over rows (missed amount of each fraud below t, plus a fee for each row above t). In a stratified resample every row is drawn once on average, so the average cost over resamples is the plain cost again, and the same t wins. A test enumerates all resamples of a 5-row case and shows the averages at 0.9 and 0.6 are exactly 45 and 40, the plain costs.

What moves between resamples is which rows sit near the cut. So `cost.smoothed_best_threshold` fixes the number of alerts k instead of the score. In each resample it flags the top k rows (cutting at the k-th highest score of that resample), takes the cost, and averages over resamples. Rows above the cut being drawn twice or not at all push the k-th alert up or down the ranking, so a cheap point that depends on one fraud sitting exactly at the cut gets averaged with its neighbours. The chosen k is turned back into a threshold: the score of the k-th highest validation row. On a tie it keeps the smaller k (fewer alerts), like `best_threshold`. Fixing the alert count is also how a fraud team plans: they staff for a number of reviews, not for a score.

### Hand example: a lucky outlier

Five validation rows, fee 10 (in `tests/test_cost.py`):

| score | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| fraud amount | 100 | legit | legit | 35 | legit |

Plain costs for 0 to 5 alerts: 135, 45, 55, 65, 40, 50. The single-sample minimum is 4 alerts (40): it pays for two legit reviews to reach the 35 fraud, and only wins by 5. With 2 frauds and 3 legit rows there are 2 x 2 x 3 x 3 x 3 = 108 equally likely stratified resamples. Mean cost of 1 alert, worked out on paper:

- both fraud draws are the 100 (1 in 4): the top row is 0.9 with two copies, cost 2 x 10 = 20
- one 100 and one 35 (2 in 4): one copy at 0.9 flagged, 35 missed, cost 45
- both are the 35 (1 in 4): the top alert is a legit row in most of the 27 legit draws and both 35s are missed. Over the 27 draws the costs add up to 2,230

Mean = (27 x 20 + 54 x 45 + 2,230) / 108 = 5,200 / 108 = 48.15. The same enumeration gives 5,290 / 108 = 48.98 for 4 alerts. So on average 1 alert is cheaper, and the smoothed chooser picks the 0.9 threshold while `best_threshold` picks 0.6. The test checks both sums exactly, and that the Monte Carlo mean from `bootstrap_alert_cost` lands within 0.5 of the exact values.

### Results on the full data

From the same bench run as the README (1,000 resamples, seed 0):

- **The choice jumps between a few dips.** For XGBoost at a fee of 2 the resample thresholds raise between 41 and 1,263 validation alerts (2.5 and 97.5 percentiles); the median resample picks the same 183-alert cut as the plain choice. At a fee of 20 the range is 30 to 47 alerts, but the test cost of those choices still runs from 4,874.54 to 6,701.50. A cost curve with several near-equal dips is exactly the case where 57 frauds cannot pick one reliably.
- **The smoothed choice was cheaper on test in 3 of the 9 model and fee cases**: XGBoost at fee 5 (2,993.27 vs 3,383.09) and fee 20 (3,938.27 vs 4,874.54), and the random forest at fee 20 (3,821.01 vs 3,998.27). In all three it also beat the 0.5 cut-off, and for XGBoost at fee 20 it landed on the hindsight best (3,938.27). In the other 6 cases it cost more than the plain choice, by 5 to 135.
- **It does not fix the random forest at fees 2 and 5.** Both choosers sit near a 0.026 cut-off (557 to 612 validation alerts), and on test that costs 3,293.89 to 4,844.89 against 2,768.27 to 2,963.27 at 0.5. Resampling the validation rows cannot see this, because the whole validation period favours the low cut-off. It is a change between periods, not noise inside one; section 11 checks this with rolling windows.

Read with care: this is one test period with 75 frauds, so 3 large wins and 6 small losses do not prove the smoothed chooser is better. The pipeline, the cost table above it and the Streamlit page still use the plain single-sample choice; the bench reports the smoothed one next to it.

## 11. Rolling time windows: more than one test period

Everything above rests on one test period with 75 frauds. A single period can be lucky or unlucky for a model or a threshold, and the bootstrap in sections 7 and 10 only resamples rows inside that period, so it cannot see a change from one period to the next. Rolling windows repeat the full train, choose, test cycle on several later periods.

### How the windows are cut

`split.rolling_windows(df, n_windows)` sorts the rows by `Time` and cuts them into `n_windows + 2` blocks of about equal row count. Window k (counting from 1) trains on blocks 1 to k, picks the threshold on block k + 1 and is tested on block k + 2. The training part grows with each window (an expanding window), and each test block comes after every row used to fit the model or choose the threshold. Rows with the same timestamp stay in the same block, the later one, the same rule as `time_split`.

Hand example (it is a test in `tests/test_split.py`): ten rows with times 0 to 9 and three windows give five blocks of two rows, so the cuts are at times 2, 4, 6 and 8.

| window | train | validation | test |
|---|---|---|---|
| 1 | 0, 1 | 2, 3 | 4, 5 |
| 2 | 0 to 3 | 4, 5 | 6, 7 |
| 3 | 0 to 5 | 6, 7 | 8, 9 |

Window 3 is exactly the 60 / 20 / 20 split of section 4. That holds on the real data too (a test checks it), so the main tables are window 3 and windows 1 and 2 are two earlier periods added in front. The tests also check that the test blocks never overlap, that each test block is the next window's validation block, and that the test blocks together cover every row from block 3 on.

`python -m fraud_triage.bench --data full --windows 3` refits all three models on each window and reports average precision and the cost at the validation-chosen threshold and at 0.5 for fees 2, 5 and 20.

### Results on the full data

| window | train rows (frauds) | test hours | test frauds | logistic regression | random forest | XGBoost |
|---|---|---|---|---|---|---|
| 1 | 56,959 (157) | 20.4 to 33.4 | 119 | 0.678 | 0.809 | 0.788 |
| 2 | 113,921 (241) | 33.4 to 40.3 | 57 | 0.700 | 0.771 | 0.761 |
| 3 | 170,882 (360) | 40.3 to 48.0 | 75 | 0.745 | 0.806 | 0.788 |

(average precision on each test block, from the README table)

- **The model ranking holds.** Forest first, XGBoost second, logistic regression third, in every window. The forest's lead over XGBoost is 0.010 to 0.020, about the same size as in section 7, where the intervals overlapped. Three windows in the same order make the ranking more believable than one, but the gap stays small and the windows are not independent (they share training rows, and one window's test block is the next one's validation block).
- **Picking a threshold from money always beats doing nothing.** In all 27 window, model and fee cases the validation-chosen threshold cut the cost of flagging nothing by 37 to 68 percent.
- **It does not reliably beat 0.5.** It won 9 of 9 cases for logistic regression, because balanced weighting puts that model's 0.5 cut-off far too low in every window (at a fee of 20 in window 2, 0.5 cost 44,486.74 against 6,112.56). For the random forest it won 5 of 9 and for XGBoost 2 of 9. With 57 to 119 frauds per validation block, the cheapest point on the validation cost curve is not a good guide to the next block for the two tree models.
- **The random forest problem from section 10 is one period.** In window 3 the forest's choice at fees 2 and 5 raised 472 test alerts and lost to 0.5 badly. In windows 1 and 2 the same rule raised 111 to 125 alerts and beat 0.5 five times out of six. The low cut-off comes from one validation block (hours 33.4 to 40.3), which is the change between periods that section 10 suspected.

Window 2 has the lowest average precision for both tree models, and its test block has only 57 frauds, the fewest of the three. Whether that block is harder or just small cannot be told apart from three windows.

## 12. A fixed number of reviews per day

Sections 8 to 11 price every alert with a fee. Many fraud teams do not think that way: they have a fixed number of analysts, so they can review about N cases a day whatever the fee. The question then is not "where is the cheapest threshold" but "which N cases should we look at today". `capacity.py` answers it two ways and compares them.

### The two rules

- **Model rule**: within each day, review the N transactions with the highest model score.
- **Amount rule**: within each day, review the N largest transactions. This needs no model at all, so it is the baseline a model has to beat. It is a fair rival: big transactions are where the big losses are, and a model that only catches small frauds can lose to it in dollars.

The day comes from `Time`, which counts seconds from the first transaction: day = floor(Time / 86400). Seconds 0 to 86,399 are day 0 and 86,400 starts day 1. The data covers two days: 144,786 transactions on day 0 and 140,021 on day 1 (the last `Time` is 172,792).

If a day has fewer than N transactions, all of them are reviewed, so the number of alerts on a day is always min(N, rows that day). A test checks this for N from 0 to 10 on a hand-built table with 5, 1 and 3 rows on its three days.

Ties: if two transactions in a day have the same score (or the same amount for the amount rule), the earlier `Time` goes first, and if `Time` is also equal, the row that comes first in the table. That makes the pick the same on every run and, when times differ, independent of how the rows happen to be ordered (a test shuffles the table 20 times and gets the same rows).

Both rules report alerts per day, frauds caught and fraud dollars caught (a reviewed fraud is counted as fully stopped, the same assumption as section 8), and the share of all fraud dollars that was caught.

### Hand example: two days, two reviews a day

Eight transactions (it is a test in `tests/test_capacity.py`):

| row | Time | day | score | amount | fraud |
|---|---|---|---|---|---|
| 0 | 100 | 0 | 0.90 | 20 | yes |
| 1 | 200 | 0 | 0.70 | 300 | yes |
| 2 | 300 | 0 | 0.40 | 500 | no |
| 3 | 400 | 0 | 0.10 | 900 | no |
| 4 | 90,000 | 1 | 0.80 | 50 | yes |
| 5 | 90,100 | 1 | 0.80 | 70 | yes |
| 6 | 90,200 | 1 | 0.95 | 10 | no |
| 7 | 90,300 | 1 | 0.05 | 400 | no |

Total fraud: 4 frauds, 20 + 300 + 50 + 70 = 440 dollars. Budget N = 2 per day.

Model rule:
- day 0: the top two scores are 0.90 and 0.70, both frauds, 20 + 300 = 320 caught
- day 1: the top score is 0.95 (legit). Rows 4 and 5 tie at 0.80; row 4 is earlier (90,000 < 90,100), so it takes the second slot: 50 caught. Row 5's 70 is missed only because of the tie rule.
- total: 3 frauds, 370 dollars, 370 / 440 = 84 percent of fraud dollars

Amount rule:
- day 0: the two largest are 900 and 500, both legit, nothing caught
- day 1: the two largest are 400 (legit) and 70 (fraud), 70 caught
- total: 1 fraud, 70 dollars, 16 percent

So on this toy the model catches 300 dollars more with the same four reviews. It is built so the frauds are not the biggest transactions; on real data the amount rule is a harder rival when large frauds are common.

### What this does not capture

- Picking the top N of a day needs every score of that day, so it is a review queue worked at the end of the day (or with hindsight inside the day). A team reviewing live has to decide on each alert as it arrives, which is closer to a fixed threshold.
- On this data the test part (hours 40.3 to 48.0, section 11) lies entirely inside day 1, so on test a "daily" budget is spent over the last 7.7 hours only. Over a full day the same N reviews would face about three times as many transactions and frauds, so the shares below are likely higher than a real daily budget of that size would give.
- Every review counts the same. In practice a large case may take longer to check than a small one.

### Results on the real test part

`python -m fraud_triage.bench --data full --windows 3 --save --readme` runs both rules at 50, 100 and 200 reviews a day on the 56,962 test transactions (75 frauds, 7,729.26 in fraud amount) with the scores of each of the three models. The numbers are in `reports/benchmark.json` under `capacity` and in the README table.

| reviews a day | largest amounts | logistic regression | random forest | XGBoost |
|---|---|---|---|---|
| 50 | 0 frauds, 0.0% | 49 frauds, 56.7% | 49 frauds, 45.3% | 47 frauds, 49.0% |
| 100 | 0 frauds, 0.0% | 59 frauds, 65.9% | 59 frauds, 69.0% | 58 frauds, 65.9% |
| 200 | 0 frauds, 0.0% | 63 frauds, 69.3% | 64 frauds, 69.5% | 62 frauds, 69.4% |

(percent = share of the 7,729.26 fraud dollars caught)

How to read it:

- The amount rule finds nothing because frauds in this data are mostly small. The largest test fraud is 1,504.93, and 218 transactions in the test part are larger than that, all legit; the 200th largest amount is 1,578.99. Fraudsters on these cards rarely tried large amounts, so "check the big ones" is the wrong rule here. On the toy above the amount rule caught 16 percent; on the real data it catches 0.
- The first 50 reviews do most of the work: the models catch 47 to 49 of the 75 frauds with them. At 50 reviews the share of dollars differs more than the count (45.3 to 56.7 percent), because one fraud of 996.27 is 12.9 percent of all fraud dollars by itself. Logistic regression ranks it 47th and gets it inside 50; the random forest (64th) and XGBoost (65th) do not. So the model with the lowest average precision caught the most dollars at 50. That is luck of one case, not a better model.
- After 100 reviews the curve is almost flat. From 100 to 200 each model adds 4 or 5 frauds and 41 to 268 dollars. About 2,360 stays missed at 200 (11 to 13 frauds). 1,731.29 of it is two frauds: one of 1,096.99 that the models rank between 5,687th and 15,054th, and one of 634.30 ranked between 476th and 5,554th. A bigger queue of the same ranking does not reach them; catching them needs a better model, not more analysts.

The ranks of single frauds in the last two bullets come from refitting each model on the train part with seed 0 (the same fit the benchmark makes) and ranking the test scores; they are not stored in benchmark.json.

## 13. Which features drive the score: SHAP

A score of 0.97 tells an analyst to look, but not why. SHAP splits one transaction's score into a starting value plus one push per feature. For XGBoost the split is done on the raw score, the log odds before the sigmoid (`score = 1 / (1 + exp(-margin))`), because that is where the trees add up. `explain.shap_values` uses `shap.TreeExplainer`, which computes the values exactly from the tree structure, so no background sample or approximation is involved.

The rule that makes it trustworthy: for every row, base value + sum of the 29 SHAP values = the model's raw log odds. `tests/test_explain.py` checks this on 200 test rows of the extract, and `python -m fraud_triage.explain --data full` checks it on all 56,962 test rows (largest gap 1.3e-05, float32 rounding in the trees).

### A one-split example by hand

This is a test in `tests/test_explain.py`. Eight rows, only V14 differs: six rows with V14 = 0 (one fraud) and two with V14 = 1 (both fraud). One XGBoost tree with one split, learning rate 1, no regularisation, starting at probability 0.5 (log odds 0).

- At p = 0.5 each row has gradient p - y (0.5 for legit, -0.5 for fraud) and hessian p(1 - p) = 0.25.
- Left leaf (V14 = 0): gradients sum to 5 x 0.5 - 0.5 = 2, hessians to 1.5, leaf value = -2 / 1.5 = -4/3.
- Right leaf (V14 = 1): gradients sum to -1, hessians to 0.5, leaf value = 2.
- Base value = what the model says before it knows V14 = the leaf values averaged by hessian weight ("cover"): (1.5 x -4/3 + 0.5 x 2) / 2 = -0.5.
- SHAP of V14 = own leaf - base: -4/3 + 0.5 = -5/6 for the six left rows, 2 + 0.5 = 2.5 for the two right rows. Every other feature gets exactly 0.
- Check: -0.5 + -5/6 = -4/3 and -0.5 + 2.5 = 2, the two leaf values.
- Mean absolute SHAP of V14 = (6 x 5/6 + 2 x 2.5) / 8 = 1.25.

Note the base value is not the fraud rate (3 of 8 here): it is the hessian weighted average of the leaves, which is what XGBoost's trees store.

### The global ranking

`explain.global_ranking` takes the mean of |SHAP| over all rows for each feature and sorts largest first (ties keep the model's column order). The absolute value matters: a feature that pushes half the rows up by 1 and half down by 1 has mean SHAP 0 but clearly matters. The share column is each feature's part of the total, so the 29 shares add up to 1.

On the full test part (numbers in `reports/shap_global_full.json` and the README table):

- V4 (1.4879), V14 (1.3761) and V12 (1.0696) are the top three, 34.7 percent of the total push. `Amount` is 11th (2.8 percent). V15 is last (1.0 percent).
- The base value is 1.6208 log odds, a probability of 0.835, while only 0.13 percent of test rows are fraud. That is the class weighting: `scale_pos_weight` multiplies each fraud's gradient and hessian by about 474, so the trees are fit to data that is about half fraud and the cover weighted average leans to fraud. For a legit row the features have to pull the score far down from there, which is why every top feature has a negative mean SHAP on legit rows.
- Because 56,887 of the 56,962 rows are legit, the global ranking mostly measures how features push legit rows down. The per-class means show the fraud side: V14 adds +2.493 on frauds on average, V10 +0.826 and V4 +0.726, while V11 (4th overall) adds only +0.003 to frauds and works by pushing legit rows down (-0.649).

### Reading the summary figure

![SHAP summary of the XGBoost model on the test part](img/shap_summary.png)

Left: mean |SHAP| of all 29 features. Right: one dot per test transaction for the top 10 features, x = its SHAP value (right of 0 pushes towards fraud), colour = where its feature value sits among the test rows (light = low, dark = high). For V14 the light dots are on the right: low V14 pushes towards fraud. For V4 the dark dots are on the right: high V4 pushes towards fraud.

### What SHAP does not tell you

- V1 to V28 are PCA components of features the bank kept secret. "Low V14 raises the score" is true about the model but cannot be turned into a reason an analyst can check, like a new merchant or a foreign card. The figure carries that note at the bottom.
- SHAP explains the model, not fraud. If the model leans on a feature by chance, SHAP shows that lean faithfully.
- PCA components are uncorrelated over the whole data (largest absolute correlation between two of V1 to V28 on all 284,807 rows is 2e-14), but not within frauds: on the 492 frauds V14 and V12 have an absolute correlation of 0.80 and V4 and V14 of 0.64. When two features move together the model can lean on either, so the credit between V14 and V12 could shift with a different fit.
- This is one fit (seed 0) on one test period, with no intervals. A different seed or period could swap neighbours in the ranking, especially below the top three, where many features sit within 0.05 of each other.

## 14. Why was this one case flagged? The SHAP waterfall

The global ranking averages over 56,962 rows. An analyst holding one alert needs the same split for that one row: base value plus one push per feature equals that transaction's raw score. `explain.case_explanation(model, row, top_k)` does this:

1. Compute the 29 SHAP values of the row (same TreeExplainer as above).
2. Sort them by absolute size, largest first. Ties keep the model's column order, so the result is the same every run.
3. Keep the first `top_k` as `top`; `up` are the positive ones (towards fraud), `down` the negative ones (towards legit). Everything outside the top is summed into one number, `rest`, so the parts still add up: base + sum(top) + rest = raw score.

`explain.waterfall_figure` draws that sum as a walk. The first bar starts at the base value, each next bar starts where the last one ended, red bars go right (towards fraud), blue go left, a grey bar holds the rest, and the last bar ends exactly at the case's score. A fixed note under the chart says that V1 to V28 are PCA components without business meaning.

### Hand example

This is `test_case_from_values_toy_row_by_hand`. Five features with base value 1.0 and SHAP values a = +0.5, b = -2.0, c = +3.0, d = -0.5, e = +0.1, top_k = 3.

- By absolute size: c (3.0), b (2.0), then a and d tie at 0.5; a comes first because it is earlier in the column order, then e (0.1).
- top = c +3.0, b -2.0, a +0.5. up = c, a. down = b.
- rest = d + e = -0.5 + 0.1 = -0.4.
- Raw score = 1.0 + 3.0 - 2.0 + 0.5 - 0.4 = 2.1, a fraud probability of 1 / (1 + e^-2.1) = 0.891.

The waterfall for this row would go 1.0 to 4.0 (c), 4.0 to 2.0 (b), 2.0 to 2.5 (a), 2.5 to 2.1 (other 2 features).

On the real model, `test_case_top_k_largest_and_adds_up_on_flagged_rows` takes the 5 highest scored test rows of the extract and checks for top_k = 1, 5 and 29 that nothing left out of the top is larger in absolute value than what is in it, and that base + SHAP values equals the model's raw score (to 1e-4, float32 trees).

### The highest scored test transaction

`python -m fraud_triage.explain --data full` also explains the test row with the highest score and saves `docs/img/shap_case.png` (table in the README). It is a fraud of 0.01, probability 0.9999, raw score 9.2876 log odds. From the base value 1.6208, V14 alone adds 3.26 of the 7.67 log odds climb, then V10, V4 and V12 add about 1.0 to 1.2 each. V8 (-0.33) and the 21 features outside the top 8 (-0.37 together) pull it back a little.

Two things to notice:

- The amount is 0.01 but `Amount` gives only +0.026 here (27th of 29). In the test part 28 of the 75 frauds are for 1.00 or less, and 6 of the 8 highest scored rows (all frauds) are too. The model flags them through the PCA components, not through the small amount itself.
- The case pushes are much larger than the global averages (V14 +3.26 here against a mean |SHAP| of 1.38), because this is an extreme row. One case does not tell you how the model treats other cases.

### Limits of the per-case view

Everything in "What SHAP does not tell you" above applies, and one more thing: SHAP splits credit between features that move together. V14 and V12 are correlated 0.80 on frauds, so in a case where both are very low the split of credit between them could come out differently with another fit (not measured here).

## 15. The alert queue in the app

The cost view says where to cut; the queue is what an analyst works through after the cut. `cost.alert_queue(frame, threshold)` takes the scored test part and keeps every row with score at or above the threshold, the same rule `cost.cost_at` uses, so the queue always has exactly as many rows as the alert count in the headline. It sorts them by score, highest first. When two scores are equal the earlier row comes first, so the order is the same every run. Each row keeps its position in the test part, which the page uses to find the transaction again and run `explain.case_explanation` on it.

### Hand example

This is `test_alert_queue_sorted_by_score_ties_to_earlier_row`. Six transactions one hour apart with scores 0.30, 0.80, 0.95, 0.80, 0.10, 0.60 and threshold 0.6.

- Flagged (score at least 0.6): rows 1, 2, 3 and 5. Row 5 is exactly at 0.6 and is in.
- By score: row 2 (0.95), then rows 1 and 3 tie at 0.80, so row 1 goes first, then row 5 (0.60).
- Queue: 2, 1, 3, 5. With threshold infinity (flag nothing) the queue is empty and the page says so instead of drawing a table.

### What the page does with it

The table shows test row, hour, amount, score and the true label. Picking a row draws its SHAP waterfall (section 14) right under the table. Before any pick, the top alert is shown. If the fee changes and the picked position no longer exists in the shorter queue, the page falls back to the top alert instead of failing.

### On the full data

At the default $5 fee the validation threshold is 0.1287 and the test queue has 203 alerts, 62 of them frauds (30.5 percent); at $20 it is 0.9676 with 62 alerts, 56 of them frauds (90.3 percent). The first 41 alerts are all frauds. The 42nd is legit: 0.77 at hour 45.1, score 0.9972, and its waterfall is led by V14 +3.27, V4 +1.28 and V10 +0.95, the same features that lead the top fraud's waterfall. This is the limit of the per-case view: the chart shows why the model was sure, and here the model was sure and wrong, with nothing in the PCA components to warn the analyst.

The label column is there to judge the model on past data. A live queue would not have it.

### Why the page loads a saved model

XGBoost with `subsample=0.8` and `colsample_bytree=0.8` draws which rows and columns each tree sees from a random generator. Seed 0 fixes the generator, but the draws go through the C++ standard library, and the macOS and Linux builds use different ones, so the same seed gives a different model. On the Linux CI runner a fresh fit picked 0.0974 at $2 (226 alerts, 63 frauds) and 0.977 at $5 and $20 (60 alerts, 55 frauds), not the numbers above. Neither fit is wrong, they are two draws, which is one more reason to read the queue numbers as one example and not as a property of XGBoost.

So the fit behind the README is saved with `model.save_model` as `reports/xgboost_full.json` (`python scripts/save_model.py`). That file holds the trees themselves, and scoring with fixed trees is just adding up leaf values, so it gives the same scores on any machine. The page and the full data tests load it. A full data test checks that it picks the same validation thresholds and has the same test alerts, frauds caught and cost at all three fees as `reports/benchmark.json`.

## 16. The daily alert budget in the app

Section 12 compared the two review rules at three fixed budgets in the benchmark. The page turns the budget into a slider (10 to 1,000 reviews a day) so a team lead can ask "what does one more analyst buy". For the chosen N the page calls `capacity.compare(test, N)` on the XGBoost test scores and shows three numbers: fraud dollars caught by the model rule, fraud dollars caught by the amount rule, and the total fraud amount of the test part. The first number also shows the gap to the second. The fee slider and the threshold do not enter: a fixed staff reviews N cases whatever each review costs.

### Hand example: moving the slider on the toy table

Same eight transactions as section 12 (440 dollars of fraud over two days). Moving N from 1 to 4 (`test_toy_budget_sweep_by_hand`):

| N per day | model rule picks | model caught | amount rule picks | amount caught |
|---|---|---|---|---|
| 1 | row 0 (fraud 20), row 6 (legit) | 20 | 900, 400 (both legit) | 0 |
| 2 | adds row 1 (fraud 300) and row 4 (fraud 50) | 370 | adds 500 (legit) and 70 (fraud) | 70 |
| 3 | adds row 2 (legit) and row 5 (fraud 70) | 440 | adds 300 (fraud) and 50 (fraud) | 420 |
| 4 | every row | 440 | every row | 440 |

Two things hold for any data and the app test checks both while it moves the slider:

- Neither number can pass the total fraud amount, since a fraud can only be caught once.
- Neither number can go down as N grows. The top N of a day are always inside the top N + 10 of that day, so a bigger budget reviews everything the smaller one did plus more.

### On the full data

At the default 100 a day the model rule catches 58 of 75 frauds, $5,093.21 of $7,729.26 (65.9 percent), and the amount rule catches nothing. The amount rule first catches a fraud at 220 a day, when the budget reaches the $1,504.93 fraud. At 1,000 a day the model is at $6,013.67 (77.8 percent) and the amount rule at $3,598.19 (46.6 percent). Between 500 and 1,000 the model adds a single $3.14 fraud: the frauds it ranks low stay out of reach of any queue size on the slider. The full table is in the README.

The 10 highest scores are all frauds but add up to only $144.37, because the model is most certain about tiny frauds (section 14). Counting frauds caught would make the model look better at small budgets than counting dollars does, which is why the page shows dollars.

The usual caveat applies: the test part is the last 7.7 hours of day 1, so "per day" here means per 7.7 hours.

## 17. Saving the page's models instead of training on every start

Before this step the page trained logistic regression and the random forest (and XGBoost on the extract) every time Streamlit started. That made the first load slow and made screenshots depend on how long the training took. Now `python -m fraud_triage.pipeline --data full` also writes a folder `reports/app_full/` and the page reads it.

### What is in the folder

| file | what it holds |
|---|---|
| `xgboost.json` | the XGBoost trees (on the full data this is the committed fit from section 15) |
| `val.parquet`, `test.parquet` | the validation and test parts with the XGBoost score column, the same frames the page used to build |
| `test_scores.parquet` | test scores of all three models, for the precision-recall curves |
| `meta.json` | the key: a format number, the data checksum, the data source, the seed, the model list and a checksum of `reports/xgboost_full.json` |

Parquet stores float64 values as their exact bytes, so a loaded score is the same number bit for bit, not just close. The tests compare with `np.array_equal`, not with a tolerance.

### The data checksum

`artifact.data_checksum` runs SHA-256 over the row count, then for each of the 30 model and split columns (`Time`, `V1` to `V28`, `Amount`) plus `Class` its name, its dtype and its raw bytes, in row order. Change one amount by one cent, swap two rows or store the label as int64 instead of int8 and the digest is different. Row order matters because the time split takes the first 60 percent of rows for training.

Hand example (`test_checksum_by_hand_on_two_rows`): two rows with `Time` 0 and 1, `Amount` 2.5 and 9.99, labels 0 and 1, everything else zero. The test feeds SHA-256 the text `rows=2`, then for `Time` the text `Time:<f8` (little-endian float64) and the 16 bytes of 0.0 and 1.0 written by `struct.pack`, the same for every other column, and finally `Class:|i1` with the two bytes 00 and 01. That digest has to equal what `data_checksum` returns.

### When the page trains anyway

The page computes the key it wants for the data it just read and compares it field by field with `meta.json`. It loads the folder only when all fields match. Otherwise it trains as before and the sidebar says why, for example `trained (data_sha256 differs)` or `trained (no saved artifact)`. A new committed XGBoost file also counts as a mismatch, since the saved scores came from the old trees.

The page never writes the folder itself. Only the pipeline does, so a page started on a different copy of the data cannot replace a good artifact with scores nobody checked. `meta.json` is written last: if a save stops half way the folder has no `meta.json` and reads as missing, not as a match with half new files.

### What it saves

Measured on one machine (Apple M3 Ultra, 28 cores) with the full data. The folder is 33 MB, almost all of it the two scored frames. Reading the parquet file, hashing the data (0.02 s) and loading the folder (0.05 s) replace a 6.7 s training run. The first page render through Streamlit's test runner took 2.2 s with the folder and 8.8 s without. On a 4-core CI runner the forest alone took over 120 s, so the gap there is larger. The scores loaded from the folder are identical to a fresh build, and the XGBoost scores are identical to `pipeline.saved_parts`, so every number in the README stays the same.

The folder is not committed (it is 33 MB and rebuilt by one command). On a fresh clone or on CI the page trains, as it did before.

## 18. Reading the cost curve chart

The first version of the chart drew total cost against the threshold. On the full data at a fee of 5, flagging all 56,962 test rows costs 56,962 x 5 = 284,810, and that end set the top of the y axis. The cheapest point (2,963.27) then sat at about 1 percent of the axis height, so the part that matters was a flat line near zero.

The chart now does three things differently (`plots.cost_curve_figure`):

- **x is the number of alerts, on a log scale.** Alerts are what an analyst feels, and a log axis gives as much room to 1 to 10 alerts as to 100 to 1,000. Flagging nothing (0 alerts) has no place on a log axis, so it is drawn as a dotted flat line at its cost instead. The top axis carries the score cut-off that raises 1, 10, 100, 1,000 alerts, so the threshold is still readable.
- **y is clipped to the useful region.** The top is 15 percent above the dearer of "flag nothing" and the three marked points. Anything above flagging nothing is a threshold nobody should pick. The bottom is the minimum minus 30 percent of the gap from the minimum to the top, never below zero. The x axis runs to 1.5 times the largest alert count still under the top.
- **three points are marked**, each with its own colour and marker shape: the 0.5 cut-off (grey square), the threshold chosen on validation (red circle) and the hindsight best on test (black diamond). Their legend lines give the alerts, the cut-off and the cost.

`plots.cost_marks` finds the marked points on the test curve. A threshold t flags every row with score at or above t, so it lands on the lowest cut-off of the curve that is still at or above t: that point has the same alerts and cost as `cost.cost_at(t)`. The hindsight best is the cheapest point of the curve with the same tie rule as `cost.best_threshold` (fewer alerts on a tie). The legend shows the threshold as it was picked (0.5, 0.1287), not the test score it lands on.

Hand example (in `tests/test_plots.py`): the 8-row table from section 8 at a fee of 50. The costs from flag nothing down to flag all 8 are 460, 410, 460, 490, 540, 290, 340, 390, 400.

- 0.5 lands on the 4 rows down to 0.60: 340 missed + 4 x 50 = 540.
- A validation choice of 0.40 flags 5 rows: 40 missed + 5 x 50 = 290, which is also the hindsight best.
- y top = 1.15 x max(460, 540) = 621. y bottom = 290 - 0.3 x (621 - 290) = 190.7.
- Every cut-off costs at most 621, so x runs to min(1.5 x 8, 1.05 x 8) = 8.4 alerts.

On the full data at a fee of 5 (`python -m fraud_triage.plots --data full`, saved as `docs/img/cost_curve.png`) the chart shows the y range 1,186 to 8,889 and alerts 0.8 to 2,151. Only 1,388 of the 53,603 points on the test curve (2.6 percent) cost less than the top, which is why clipping changes the picture so much. The three marks read off the chart are the same numbers as the README cost table: 0.5 gives 92 alerts for 3,096.05, the validation choice 203 alerts for 3,383.09, and the hindsight best 65 alerts for 2,963.27. A test checks this for all three fees against `reports/benchmark.json`.

What the chart makes visible: the curve falls in a few big steps between 10 and 65 alerts (each step is a large fraud being caught), then climbs slowly as every extra alert adds 5 but rarely a fraud. The validation choice sits on that slow climb, 138 alerts past the dip, which is the 419.82 gap in the README table. The dip itself is one alert wide: 64 alerts cost 3,954.54 and the 65th is a fraud of 996.27, so the cost drops by 996.27 - 5 to 2,963.27. A cut-off one test row higher would miss it, which is why the hindsight best is not something validation can be expected to find.

## 19. What CI runs and where its numbers show up

Every push and pull request runs `.github/workflows/ci.yml` on a Linux runner: the tests on the committed extract, then the full data download, the tests marked `full_data`, and the benchmark with three rolling windows. The badge at the top of the README is green when the last run on `main` passed.

GitHub Actions gives each step a file whose path is in the environment variable `GITHUB_STEP_SUMMARY`. Markdown appended to that file is shown on the run's summary page. `python -m fraud_triage.bench --summary` with no path appends the same tables it prints, under a `## benchmark, full data` heading, so anyone can read the latest CI numbers without running anything. With a path (`--summary out.md`) it appends to that file instead, which is how you can check the output locally. It appends rather than overwrites because other steps may write to the same file, and it stops with a usage error before the benchmark starts if there is neither a path nor the variable, so a typo does not cost a 90 second run.

Two things make the CI tables differ from the README. XGBoost's seeded row and column sampling gives a different fit on Linux than on macOS (section 15), so at least its rows move. The timings come from a 4-core runner instead of a 28-core one.

Two caches keep CI from repeating downloads: `actions/setup-python` keeps pip's wheels, keyed on `requirements.txt` and `pyproject.toml`, and `actions/cache` keeps `data/raw/` (the 70 MB parquet file); `scripts/fetch_data.py` skips the download when the file is already there.

## 20. The changelog and its test

`CHANGELOG.md` follows the Keep a Changelog layout: an `## [Unreleased]` section at the top for merged pull requests that are not in a release yet, then one `## [x.y.z] - date` heading per release, newest first. Inside each, bullets are grouped under `### Added`, `### Changed` and `### Fixed`. The foundation is `0.1.0` (2026-12-17), the version in `pyproject.toml` and `fraud_triage.__version__`; it went straight to `main`, so its bullets have no pull request numbers. Every later bullet ends with the pull request it came from, for example `([#29])`, and the bottom of the file turns each `[#N]` into a link to that pull request.

`tests/test_changelog.py` checks that:

- the package version has a heading with a real date, and `pyproject.toml` agrees with `__version__`
- `Unreleased` comes first, and release headings run newest first by both date and version number
- no bullet sits above the first heading
- every `[#N]` used and every heading has a link at the bottom
- every `Merge pull request #N` in `git log` has a bullet; this one is skipped on CI because the checkout there has only the latest commit, so it runs on a full local clone

The two small parsers in the test are first run on a hand-written changelog, so a broken parser cannot make the real checks pass by finding nothing.


## 21. The What I learned and Next steps sections

The README ends with two short sections. What I learned states four lessons, each tied to a number from the full data run: overlapping bootstrap intervals mean the forest is not shown to beat XGBoost; the cheapest validation threshold moves a lot with only 57 validation frauds, so the cost rule mostly fixes a badly placed 0.5 cut-off (logistic regression) rather than improving a good one; a fixed review budget depends on the ranking, not the cut-off; and SHAP on `V1` to `V28` describes the model, not a business reason. Next steps names three pieces of work (calibration, chargeback costs, drift checks) and the measured result that motivates each.

### Why calibration is first

Class weighting tells the model that a fraud counts several hundred times more than a legit row, so its scores are pushed up: they still rank well but are not probabilities. That is why logistic regression's 0.5 cut-off flags so many rows. If the scores were calibrated (isotonic or Platt scaling fitted on validation), the cost rule would no longer need one global cut-off: flag a transaction when p times its amount is more than the review fee. Hand example: a fee of 5, a transaction of 40 with p = 0.2 has an expected loss of 0.2 x 40 = 8 > 5, so flag it; a transaction of 10 with p = 0.3 gives 3 < 5, so let it through even though its score is higher.

### How the test keeps the numbers honest

`tests/test_readme_reflection.py` cuts each section out of the README (from its `## ` heading to the next one), drops link targets so an anchor like `#14-...` is not read as a quoted number, and runs the same checker as the precision and recall note: every number must be a value in `reports/benchmark.json` rounded to the shown places, or that value times 100 when it is followed by "percent". The test also checks that the required headings (Problem, Approach, Architecture, Results, How to run, Limitations, What I learned, Next steps) are all there in that order, and re-checks the claims behind the lessons straight from the json (the XGBoost choice wins at a fee of 2 and loses at 5, the two intervals overlap, the amount rule catches no fraud at 50, 100 or 200 a day).


## 22. The 1.0.0 release

The version number follows Semantic Versioning: `major.minor.patch`. A bug fix that changes no output format bumps the patch (1.0.0 to 1.0.1), a new feature that keeps old commands and files working bumps the minor (1.0.0 to 1.1.0), and a change that breaks something a user relies on, for example renaming a key in `reports/benchmark.json` that a script reads, bumps the major (1.0.0 to 2.0.0). Before 1.0.0 anything may change; 1.0.0 says the design in docs/DESIGN.md is built and the commands in the README are the stable way to use it.

What the release did:

1. Rerun the full benchmark with three windows, `--save` and `--readme`, so `reports/benchmark.json` and the README Results block come from one fresh run. Every model is fit with seed 0 and the bootstrap draws use seed 0 too, so on the same machine the accuracy and cost numbers must come out the same. They did: the json diff touched only the timing fields. A changed metric here would have meant a library upgrade or a bug, and would have had to be explained before releasing.
2. Rerun `python -m fraud_triage.plots --data full` and `python -m fraud_triage.explain --data full`. The PNGs came out identical, which is a second check that the fit did not change. The page GIF was recaptured with `scripts/screenshot.py`; only its first frame differs, in a small patch, because it is a capture of a live browser.
3. Set the version to 1.0.0 in `pyproject.toml` (what pip sees) and in `src/fraud_triage/__init__.py` (what `fraud_triage.__version__` gives). They are two copies of one fact, so `tests/test_version.py` fails when they disagree.
4. In `CHANGELOG.md`, add `## [1.0.0] - 2026-12-18` under an empty `Unreleased`, with a short summary of what the release does and the pull request bullets moved under it. The link at the bottom compares the foundation commit with the `v1.0.0` tag, which is made when the release is merged to `main`.

`tests/test_version.py` also checks that the release section has a summary line and at least 10 bullets, using a small parser that is first run on a hand-written changelog: for `## [1.0.0] ... - a` followed by `## [0.1.0] ... - b` and a link line, it must return only `- a` for 1.0.0 and only `- b` for 0.1.0.

## 23. A bug found by feeding the code odd input

For issue 43 every public function in `cost.py` and `capacity.py` was called with empty arrays, nan, negative numbers, 2-d arrays and labels in other forms. The one that gave a silently wrong answer was the label. The code turned labels into true and false with `astype(bool)`. That is right for 0 and 1, but OpenML stores `Class` as a category with the strings `'0'` and `'1'`, and Python treats every non-empty string as true, so `'0'` became fraud too. `data.tidy` converts the column to integers, so the benchmark and the page were never affected, but anyone passing the raw column got a wrong result with no error.

Hand example (in `tests/test_cost.py`): labels `'0', '1', '0', '1'`, scores 0.9, 0.8, 0.3, 0.1, amounts 100, 50, 20, 30, cut-off 0.5, fee 5. Rows 0 and 1 are flagged. Only row 1 is fraud, so 50 is caught and row 3's 30 is missed: cost 30 + 2 x 5 = 40. With every row read as fraud, row 2 (20) and row 3 (30) count as missed, giving 50 + 10 = 60. On the 8 row toy table of section 12 the capacity view reported 8 frauds worth 2,250 instead of 4 worth 440.

The fix is one function, `cost.labels`, used by both modules. It turns the labels into numbers first (`'1'` becomes 1.0), then refuses anything that is not exactly 0 or 1, so a label of 2, -1, nan or `'yes'` stops with an error instead of being counted. Bool and float 0/1 labels give the same results as before, and all earlier tests pass unchanged.

Other odd inputs tried and left as they are: empty arrays make `cost_curve` fail with an IndexError (there is no threshold to choose, so an error is the honest outcome), and a nan score is never flagged by `cost_at` because nan >= t is false. The models here never return nan, but that case is worth a check if a new model is added.


## 24. Splitting bench.py

By issue 44 `bench.py` was the hardest module to read: 386 lines that ran the benchmark, built the terminal tables, built the README tables, rewrote the README block and wrote the CI summary. The terminal and README versions of the metrics and cost tables were written out twice, cell by cell, so a change to one column had to be made in two places and could drift.

The split follows what each piece needs. Running the benchmark needs the data, the models and the cost code. Turning a finished benchmark dict into markdown needs none of that, only the dict. So the markdown now lives in `tables.py`, which imports nothing from the package (a test checks this), and `bench.py` keeps the run, the README markers and the CI summary, 132 lines in place of 386.

Inside `tables.py` one function builds the six metric cells of a model (`metric_cells`) and one builds the seven cost cells of a fee (`cost_cells`). The terminal table puts the short model name in front and the fit and score times after; the README table puts the long label in front. A test checks on the hand made benchmark dict that the terminal row for XGBoost at a fee of 2 is exactly `| xgboost ` followed by the README row.

No number changed. Before the split the terminal tables, the README block and the CI summary text were built from `reports/benchmark.json` and saved; after it the same three were built again and compared as strings, and all three were identical. `tests/test_readme_results.py` makes the same check for the README block on every run.
