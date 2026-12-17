# Precision and recall on the fraud test part

Every number in this note is read from `reports/benchmark.json`, the saved full data run of `python -m fraud_triage.bench --data full --windows 3 --save --readme` (seed 0). Decimals are rounded from that file. `tests/test_precision_recall_doc.py` fails if any number here is not in the file, and checks the worked example table cell by cell against the matching benchmark fields.

## The test part

The data is split by time, so the model is always judged on transactions that happened after the ones it learned from. The test part is the last stretch of the timeline, seconds 145,248 to 172,792. It has 56,962 transactions and 75 of them are fraud, a fraud rate of 0.0013. Validation, the stretch just before it, has 56,963 rows and 57 frauds; training has 170,882 rows and 360 frauds.

With that few frauds accuracy says nothing. A rule that flags nothing is right on every test row except the 75 frauds, so its accuracy is close to perfect, and it catches no fraud at all. In money it costs the full fraud amount of the test part, 7,729.26.

## Precision and recall

A model gives every transaction a score. A cut-off turns scores into alerts: a transaction with a score at or above the cut-off is sent to an analyst. Every alert is either a caught fraud or a false alarm, and every fraud is either caught or missed. Two shares come out of those counts:

- precision = caught frauds / alerts. When the analyst opens an alert, how often is it real fraud? Low precision means the team spends its time on false alarms.
- recall = caught frauds / all frauds in the part (here 75). How much of the fraud did the alerts find? Low recall means fraud goes through unseen.

Lowering the cut-off sends more transactions to review. Recall can only go up or stay the same, because a fraud that was flagged stays flagged. Precision usually goes down, because most of the extra alerts are legit transactions. That is the whole trade-off, and the cut-off is the dial.

## Worked example: XGBoost on the test part

These are the XGBoost scores on the 56,962 test transactions, at four rules. The review fee is 5 per alert, and the cost of a rule is the amount of every missed fraud plus the fee for every alert.

| rule | cut-off | alerts | caught frauds | missed frauds | precision | recall | missed fraud amount | review cost | total cost |
|---|---|---|---|---|---|---|---|---|---|
| default cut-off | 0.5 | 92 | 58 | 17 | 0.6304 | 0.7733 | 2636.05 | 460.00 | 3096.05 |
| chosen on validation | 0.1287 | 203 | 62 | 13 | 0.3054 | 0.8267 | 2368.09 | 1015.00 | 3383.09 |
| cheapest on test (hindsight) | 0.9095 | 65 | 57 | 18 | 0.8769 | 0.7600 | 2638.27 | 325.00 | 2963.27 |
| flag nothing | none | 0 | 0 | 75 | undefined | 0.0000 | 7729.26 | 0.00 | 7729.26 |

The first row by hand: at the 0.5 cut-off XGBoost raises 92 alerts and 58 of them are fraud, so precision is 58 / 92 = 0.6304. The test part has 75 frauds and 58 were caught, so recall is 58 / 75 = 0.7733. The 17 missed frauds add up to 2636.05, and 92 reviews at 5 each cost 460.00, so the total is 3096.05.

Reading down the table:

- Moving the cut-off from 0.5 down to 0.1287 grows the queue from 92 to 203 alerts and catches 62 frauds instead of 58. Recall goes up from 0.7733 to 0.8267, but precision falls from 0.6304 to 0.3054: most of the new alerts are false alarms.
- Moving it up to 0.9095 gives 65 alerts with 57 frauds. Precision rises to 0.8769 and recall drops only to 0.7600, because the top of the ranking is almost all fraud.
- Flagging nothing has recall 0 and no precision at all (there are no alerts to divide by), which is why `cost_at` stores it as `None`.

## The cost trade-off

Precision and recall count transactions; the business counts dollars. In the cost used here a false alarm costs the review fee and a missed fraud costs its own amount, so the cheapest cut-off depends on the fee:

- At a fee of 2 the cheapest test cut-off for XGBoost raises 476 alerts with precision 0.1366 and recall 0.8667 (total 2670.73). Reviews are cheap, so it pays to chase the last frauds through many false alarms.
- At a fee of 5 and at a fee of 20 the cheapest test cut-off is the 0.9095 row above: 65 alerts, precision 0.8769, recall 0.7600 (totals 2963.27 and 3938.27). Reviews are dear, so only the confident alerts are worth opening.

The cut-off has to be picked before the test period is seen, so the pipeline picks it on validation and freezes it. With only 57 validation frauds that choice is noisy. At a fee of 5 the validation choice (203 alerts, 3383.09) was dearer on test than the plain 0.5 cut-off (92 alerts, 3096.05). At a fee of 2 it was cheaper (2774.09 against 2820.05). At a fee of 20 it picked 62 alerts and cost 4874.54, against 4476.05 at 0.5. A higher recall is not automatically better: the extra frauds the validation choice caught at a fee of 5 cut the missed amount from 2636.05 to 2368.09, but the extra reviews raised the fee bill from 460.00 to 1015.00.

## The precision-recall curve and average precision

Sliding the cut-off over every distinct score and plotting precision against recall at each step gives the precision-recall curve (`docs/img/pr_curves.png`). Average precision sums it up in one number:

AP = sum over cut-offs of (recall gain at that cut-off) x (precision at that cut-off)

Each of the 75 test frauds raises recall by 1 / 75 when the cut-off reaches it, so AP is the average of the precision you see at the moment each fraud enters the alert list. It only looks at the ranking, not at any one cut-off, and a fraud ranked below many legit rows pulls it down through the low precision at its position.

| model (test part) | average precision | 95 percent interval | recall at 90 percent precision | precision at 80 percent recall |
|---|---|---|---|---|
| logistic regression | 0.7451 | 0.638 to 0.850 | 0.6800 | 0.4918 |
| random forest | 0.8062 | 0.722 to 0.884 | 0.7333 | 0.5042 |
| XGBoost | 0.7882 | 0.699 to 0.869 | 0.7467 | 0.5310 |

- Recall at 90 percent precision is the most fraud a queue can catch while at least nine in ten of its alerts stay real. For XGBoost that is 0.7467 of the frauds.
- Precision at 80 percent recall is the best precision once the queue must catch at least that share of the frauds. Every model is near a coin flip there (0.4918 to 0.5310), because the last frauds sit among many legit rows.
- The intervals come from 1,000 stratified bootstrap resamples of the test rows. The random forest has the highest average precision, but its interval overlaps the XGBoost one (0.722 to 0.884 against 0.699 to 0.869), so these 75 frauds do not show that one is better than the other.

## The no-skill line

A scorer that ranks at random puts fraud in front of the analyst at the fraud rate, whatever the cut-off: precision is about 0.0013 at every recall on this test part. That flat line is the no-skill line on the precision-recall plot, and its expected average precision is the fraud rate, 0.0013. The models sit far above it (0.7451, 0.8062 and 0.7882).

This is why the project reports average precision and not ROC AUC. On ROC AUC a random scorer gets 0.5 no matter how rare fraud is, and the false positive rate is divided by the tens of thousands of legit rows, so thousands of false alarms barely move it. Precision divides by the alerts, which are what an analyst actually has to read.

## What to say in an interview

- Fraud is 0.0013 of the test part, so accuracy is useless and I judge the ranking with average precision against the no-skill line at the fraud rate.
- Precision is how many alerts are real, recall is how much fraud the alerts catch; the cut-off trades one for the other.
- At the 0.5 cut-off XGBoost raised 92 alerts, 58 of them fraud: precision 0.6304, recall 0.7733.
- I pick the cut-off from money (missed fraud amounts plus a fee per alert), and the best precision and recall mix moved with the fee: 476 alerts at a fee of 2, 65 at a fee of 20.
- With 57 validation frauds the chosen cut-off was noisy, and it lost to 0.5 on test at a fee of 5 (3383.09 against 3096.05). I report that gap instead of hiding it.
