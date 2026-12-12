# Part B, Stage 2: Cancellation-risk classifier

> **Note to author (delete before submission):** tables between the
> `BEGIN AUTO` / `END AUTO` markers are written by `scripts/partB_cancel.py`.
> The prose outside them is a draft: rewrite it in your own words.

Reproduce with `PYTHONPATH=. python scripts/partB_cancel.py` (after Part A).

**Business costs:** a missed cancellation (false negative) costs INR 120, a
wasted rider dispatch. A flag on an order that would have completed (false
positive) costs INR 15, a proactive confirmation call.

## 1. Framing and imbalance diagnostics

**Positive class:** `cancelled = 1`, meaning the order is cancelled before delivery.
The model scores each order at the moment it is placed.

<!-- BEGIN AUTO:framing -->
| set | completed (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

- Accuracy of a 'never cancelled' dummy classifier on the test set: **0.9344**.

- Precision-recall AUC of a no-skill classifier = the test positive rate = **0.0656**.
<!-- END AUTO:framing -->

**Why not accuracy or ROC-AUC (draft):** a model that never predicts a
cancellation is already about 93 percent accurate while catching zero
cancellations, so accuracy mostly rewards getting the easy majority class right.
ROC-AUC is also flattering here: its false-positive rate is divided by the huge
number of completed orders, so thousands of false alarms barely move it. The
precision-recall AUC focuses on the rare positive class. Its no-skill level is
the positive rate (about 0.066), so it shows directly how much better than
chance we are at finding cancellations and how many of the flags are real.

## 2. Leakage audit with evidence

<!-- BEGIN AUTO:leakage -->
- Logistic regression trained **with** `refund_issued` and `delivery_time_min`: test ROC-AUC **0.9978**.
- In the training set, `refund_issued` is 1 for **100.0%** of cancelled orders (the generator sets it to 1 for every cancellation).
<!-- END AUTO:leakage -->

**Why these columns are removed (draft):** a near-perfect AUC is the classic
signature of leakage. `refund_issued` is written *after* the outcome: every
cancelled order gets a refund, so the column is effectively the label.
`delivery_time_min` only exists once the order has been delivered, and a
cancelled order is never delivered. Neither is known when the order is placed,
which is when the model must score it. Both are removed, and everything below
uses the leak-free Stage 1 feature set.

**Leakage register additions for Stage 2** (the Stage 1 register still applies):

| column | used? | reason |
|---|---|---|
| `refund_issued` | excluded | recorded after the outcome; equals 1 for every cancellation (target leakage) |
| `delivery_time_min` | excluded | only known after delivery, which a cancelled order never reaches (target leakage) |
| `prep_time_min` | excluded (same decision as Stage 1) | the actual preparation time is not known when the order is placed; `avg_prep_min` from restaurants is used instead |
| `rider_load` | kept (same decision as Stage 1) | the current load of assigned riders is known to dispatch at order time |
| `order_id`, `customer_id`, `cancelled` | excluded | identifiers and the target itself |

## 3. Logistic regression

<!-- BEGIN AUTO:logistic -->
**Default logistic regression, threshold 0.5 (test set)**

| | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 2228 (TN) | 7 (FP) |
| actual 1 | 142 (FN) | 15 (TP) |

Precision 0.6818, recall 0.0955, F1 0.1676. Hand check from the cells: precision = TP/(TP+FP) = 0.6818, recall = TP/(TP+FN) = 0.0955, F1 = 2PR/(P+R) = 0.1676; all three asserted equal to scikit-learn within 1e-12.

**Class prediction vs predicted probability for five test orders**

| order_id | actual | predict() class | predict_proba() P(cancel) |
|---|---|---|---|
| 100376 | 0 | 0 | 0.0217 |
| 105045 | 0 | 0 | 0.2274 |
| 105272 | 0 | 0 | 0.0097 |
| 104708 | 0 | 0 | 0.0076 |
| 101619 | 1 | 1 | 0.5379 |

**Logistic regression with class_weight='balanced', threshold 0.5 (test set)**

| | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 1662 (TN) | 573 (FP) |
| actual 1 | 41 (FN) | 116 (TP) |

Precision 0.1684, recall 0.7389, F1 0.2742.
<!-- END AUTO:logistic -->

**What changed with class weights (draft):** at 0.5 the default model almost
never predicts a cancellation (high precision, very low recall), because the
rare class barely moves the loss. Weighting each class inversely to its
frequency makes a missed cancellation count about 14 times more, which moves the
probabilities up. Recall jumps, precision drops, and F1 improves. The
five-order table shows that `predict()` is simply `predict_proba() >= 0.5`.
The probabilities carry more information than the 0/1 labels, which is why
the threshold is tuned by business cost later.

## 4. Resampling inside the validation loop

<!-- BEGIN AUTO:resampling -->
Stratified 5-fold CV on the training set (`StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds for every approach). Metrics at the default 0.5 threshold except the two AUCs. XGBoost `scale_pos_weight` = negatives / positives = 14.284.

| approach | precision | recall | f1 | pr_auc | roc_auc | pr_auc_fold_std |
|---|---|---|---|---|---|---|
| (a) logistic regression, default | 0.5135 | 0.0527 | 0.0949 | 0.2601 | 0.7790 | 0.0349 |
| (e) XGBoost, scale_pos_weight | 0.1716 | 0.6198 | 0.2685 | 0.2591 | 0.7734 | 0.0310 |
| (d) random forest, class weights | 0.2401 | 0.4170 | 0.3042 | 0.2487 | 0.7711 | 0.0398 |
| (c) logistic regression + SMOTE (train folds only) | 0.1528 | 0.6822 | 0.2496 | 0.2480 | 0.7738 | 0.0308 |
| (b) logistic regression, class weights | 0.1503 | 0.6790 | 0.2460 | 0.2471 | 0.7761 | 0.0304 |

**Chosen approach (highest mean CV PR-AUC): (a) logistic regression, default** (0.2601). Runner-up: (e) XGBoost, scale_pos_weight (0.2591). Gap 0.0010 vs fold standard deviation 0.0349: **a near-tie**; the stated criterion still picks the first.

SMOTE pipeline structure (imblearn, so the sampler only runs inside `fit` on the training folds):

```
features: FunctionTransformer -> prep: ColumnTransformer -> smote: SMOTE -> model: LogisticRegression
```
<!-- END AUTO:resampling -->

**Reading the table (draft):** all five approaches land around 0.25 to 0.26
PR-AUC, roughly four times the no-skill level. The gap between the top two is
far smaller than one fold standard deviation, so this is a **near-tie**. By the
stated criterion the default logistic regression is chosen. Class weights and
SMOTE mainly *move the operating point* (much higher recall at 0.5), not the
ranking quality that PR-AUC measures. The business cost threshold in section 6
chooses the operating point explicitly.

## 5. Interpretable tree and pruning

<!-- BEGIN AUTO:tree -->
| tree | settings | train PR-AUC | test PR-AUC | train - test gap |
|---|---|---|---|---|
| unpruned | Gini, no depth limit (grew to depth 21) | 1.0000 | 0.0797 | 0.9203 |
| pruned | {'model__max_depth': 4, 'model__min_samples_leaf': 50} (chosen by stratified 5-fold CV PR-AUC on train) | 0.2033 | 0.2041 | -0.0008 |

Root-node Gini by hand: 1 - (p0^2 + p1^2) with p1 = 0.065426 gives **0.122291609574**; library `tree_.impurity[0]` = **0.122291609574**; asserted equal within 1e-9.

**Pruned tree rules** (`export_text`, depth at most 4; weights are [completed, cancelled] training counts)

```
|--- num__distance_km <= 1.517
|   |--- cat__payment_mode_cod <= 0.500
|   |   |--- num__order_value_inr <= 0.021
|   |   |   |--- num__rider_load <= 0.361
|   |   |   |   |--- weights: [3617.000, 61.000] class: 0
|   |   |   |--- num__rider_load >  0.361
|   |   |   |   |--- weights: [1564.000, 82.000] class: 0
|   |   |--- num__order_value_inr >  0.021
|   |   |   |--- num__rider_load <= 1.073
|   |   |   |   |--- weights: [1423.000, 92.000] class: 0
|   |   |   |--- num__rider_load >  1.073
|   |   |   |   |--- weights: [220.000, 44.000] class: 0
|   |--- cat__payment_mode_cod >  0.500
|   |   |--- num__rider_load <= 1.784
|   |   |   |--- num__order_value_inr <= 0.049
|   |   |   |   |--- weights: [1181.000, 102.000] class: 0
|   |   |   |--- num__order_value_inr >  0.049
|   |   |   |   |--- weights: [232.000, 64.000] class: 0
|   |   |--- num__rider_load >  1.784
|   |   |   |--- weights: [55.000, 37.000] class: 0
|--- num__distance_km >  1.517
|   |--- num__rider_load <= 0.361
|   |   |--- cat__payment_mode_cod <= 0.500
|   |   |   |--- num__order_value_inr <= -0.001
|   |   |   |   |--- weights: [285.000, 22.000] class: 0
|   |   |   |--- num__order_value_inr >  -0.001
|   |   |   |   |--- weights: [104.000, 23.000] class: 0
|   |   |--- cat__payment_mode_cod >  0.500
|   |   |   |--- weights: [75.000, 24.000] class: 0
|   |--- num__rider_load >  0.361
|   |   |--- num__order_value_inr <= -0.161
|   |   |   |--- num__avg_prep_min <= 0.052
|   |   |   |   |--- weights: [39.000, 11.000] class: 0
|   |   |   |--- num__avg_prep_min >  0.052
|   |   |   |   |--- weights: [44.000, 6.000] class: 0
|   |   |--- num__order_value_inr >  -0.161
|   |   |   |--- num__hour_cos <= -1.082
|   |   |   |   |--- weights: [40.000, 13.000] class: 0
|   |   |   |--- num__hour_cos >  -1.082
|   |   |   |   |--- weights: [63.000, 45.000] class: 0
```
<!-- END AUTO:tree -->

**Reading (draft):** the unpruned tree memorises the training set (train
PR-AUC 1.0) and is close to useless on the test set, which is textbook
overfitting: it grows leaves for individual orders. Limiting the depth to 4 and
requiring at least 50 orders per leaf closes the train-test gap almost
completely, at a PR-AUC (about 0.20) a little below the logistic regression.
The split thresholds in the rules are on *standardised* values (the tree
pipeline also scales numeric features). For example `distance_km <= 1.517`
means "less than about 1.5 standard deviations above the mean distance".

## 6. Threshold tuning by business cost

<!-- BEGIN AUTO:threshold -->
Chosen model from task 12: **(a) logistic regression, default**. Out-of-fold probabilities come from `cross_val_predict` with the same stratified 5-fold split on the training set. Cost per 1,000 orders = 1000 x (120 x FN + 15 x FP) / n.

**Selected threshold: 0.12** (lowest OOF cost, INR 5706.5 per 1,000 orders). Saved to `models/cancel_threshold.json`.

**Test set at the chosen threshold vs at 0.5** (the threshold was fixed before looking at the test set)

| threshold | tn | fp | fn | tp | precision | recall | f1 | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| 0.1200 | 1973 | 262 | 72 | 85 | 0.2450 | 0.5414 | 0.3373 | 5255.0167 |
| 0.5000 | 2228 | 7 | 142 | 15 | 0.6818 | 0.0955 | 0.1676 | 7167.6421 |

Test PR-AUC of the refitted model: 0.3347; ROC-AUC 0.8079. For reference, flagging no order costs INR 7876.3 per 1,000 test orders and flagging every order costs INR 14015.5.

<details><summary>Full cost sweep on training out-of-fold probabilities (0.05 to 0.95, step 0.01)</summary>

| threshold | tn | fp | fn | tp | precision | recall | f1 | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| 0.0500 | 5726 | 3216 | 147 | 479 | 0.1296 | 0.7652 | 0.2217 | 6885.4515 |
| 0.0600 | 6245 | 2697 | 179 | 447 | 0.1422 | 0.7141 | 0.2371 | 6473.1396 |
| 0.0700 | 6710 | 2232 | 207 | 419 | 0.1581 | 0.6693 | 0.2557 | 6095.3177 |
| 0.0800 | 7032 | 1910 | 237 | 389 | 0.1692 | 0.6214 | 0.2660 | 5966.7642 |
| 0.0900 | 7307 | 1635 | 254 | 372 | 0.1854 | 0.5942 | 0.2826 | 5748.8503 |
| 0.1000 | 7538 | 1404 | 280 | 346 | 0.1977 | 0.5527 | 0.2912 | 5712.7926 |
| 0.1100 | 7723 | 1219 | 306 | 320 | 0.2079 | 0.5112 | 0.2956 | 5748.8503 |
| 0.1200 | 7862 | 1080 | 320 | 306 | 0.2208 | 0.4888 | 0.3042 | 5706.5217 |
| 0.1300 | 8006 | 936 | 339 | 287 | 0.2347 | 0.4585 | 0.3104 | 5719.0635 |
| 0.1400 | 8109 | 833 | 354 | 272 | 0.2462 | 0.4345 | 0.3143 | 5745.7149 |
| 0.1500 | 8201 | 741 | 378 | 248 | 0.2508 | 0.3962 | 0.3071 | 5902.4875 |
| 0.1600 | 8286 | 656 | 387 | 239 | 0.2670 | 0.3818 | 0.3143 | 5882.1070 |
| 0.1700 | 8346 | 596 | 404 | 222 | 0.2714 | 0.3546 | 0.3075 | 6001.2542 |
| 0.1800 | 8405 | 537 | 414 | 212 | 0.2830 | 0.3387 | 0.3084 | 6034.1764 |
| 0.1900 | 8463 | 479 | 428 | 198 | 0.2925 | 0.3163 | 0.3039 | 6118.8336 |
| 0.2000 | 8522 | 420 | 443 | 183 | 0.3035 | 0.2923 | 0.2978 | 6214.4649 |
| 0.2100 | 8557 | 385 | 451 | 175 | 0.3125 | 0.2796 | 0.2951 | 6259.9289 |
| 0.2200 | 8595 | 347 | 461 | 165 | 0.3223 | 0.2636 | 0.2900 | 6325.7734 |
| 0.2300 | 8631 | 311 | 467 | 159 | 0.3383 | 0.2540 | 0.2901 | 6344.5861 |
| 0.2400 | 8668 | 274 | 477 | 149 | 0.3522 | 0.2380 | 0.2841 | 6411.9983 |
| 0.2500 | 8695 | 247 | 486 | 140 | 0.3618 | 0.2236 | 0.2764 | 6482.5460 |
| 0.2600 | 8719 | 223 | 491 | 135 | 0.3771 | 0.2157 | 0.2744 | 6507.6296 |
| 0.2700 | 8741 | 201 | 497 | 129 | 0.3909 | 0.2061 | 0.2699 | 6548.3905 |
| 0.2800 | 8768 | 174 | 505 | 121 | 0.4102 | 0.1933 | 0.2628 | 6606.3963 |
| 0.2900 | 8782 | 160 | 514 | 112 | 0.4118 | 0.1789 | 0.2494 | 6697.3244 |
| 0.3000 | 8799 | 143 | 518 | 108 | 0.4303 | 0.1725 | 0.2463 | 6720.8403 |
| 0.3100 | 8807 | 135 | 523 | 103 | 0.4328 | 0.1645 | 0.2384 | 6771.0075 |
| 0.3200 | 8819 | 123 | 526 | 100 | 0.4484 | 0.1597 | 0.2356 | 6789.8202 |
| 0.3300 | 8830 | 112 | 530 | 96 | 0.4615 | 0.1534 | 0.2302 | 6822.7425 |
| 0.3400 | 8835 | 107 | 536 | 90 | 0.4569 | 0.1438 | 0.2187 | 6890.1547 |
| 0.3500 | 8848 | 94 | 546 | 80 | 0.4598 | 0.1278 | 0.2000 | 6995.1923 |
| 0.3600 | 8853 | 89 | 549 | 77 | 0.4639 | 0.1230 | 0.1944 | 7024.9791 |
| 0.3700 | 8858 | 84 | 555 | 71 | 0.4581 | 0.1134 | 0.1818 | 7092.3913 |
| 0.3800 | 8865 | 77 | 562 | 64 | 0.4539 | 0.1022 | 0.1669 | 7169.2099 |
| 0.3900 | 8871 | 71 | 565 | 61 | 0.4621 | 0.0974 | 0.1609 | 7197.4289 |
| 0.4000 | 8878 | 64 | 567 | 59 | 0.4797 | 0.0942 | 0.1575 | 7211.5385 |
| 0.4100 | 8882 | 60 | 569 | 57 | 0.4872 | 0.0911 | 0.1534 | 7230.3512 |
| 0.4200 | 8883 | 59 | 571 | 55 | 0.4825 | 0.0879 | 0.1486 | 7253.8671 |
| 0.4300 | 8888 | 54 | 572 | 54 | 0.5000 | 0.0863 | 0.1471 | 7258.5702 |
| 0.4400 | 8891 | 51 | 575 | 51 | 0.5000 | 0.0815 | 0.1401 | 7291.4925 |
| 0.4500 | 8893 | 49 | 576 | 50 | 0.5051 | 0.0799 | 0.1379 | 7300.8988 |
| 0.4600 | 8896 | 46 | 579 | 47 | 0.5054 | 0.0751 | 0.1307 | 7333.8211 |
| 0.4700 | 8899 | 43 | 586 | 40 | 0.4819 | 0.0639 | 0.1128 | 7416.9105 |
| 0.4800 | 8903 | 39 | 588 | 38 | 0.4935 | 0.0607 | 0.1081 | 7435.7232 |
| 0.4900 | 8905 | 37 | 592 | 34 | 0.4789 | 0.0543 | 0.0976 | 7482.7550 |
| 0.5000 | 8907 | 35 | 593 | 33 | 0.4853 | 0.0527 | 0.0951 | 7492.1614 |
| 0.5100 | 8911 | 31 | 597 | 29 | 0.4833 | 0.0463 | 0.0845 | 7536.0577 |
| 0.5200 | 8912 | 30 | 599 | 27 | 0.4737 | 0.0431 | 0.0791 | 7559.5736 |
| 0.5300 | 8913 | 29 | 600 | 26 | 0.4727 | 0.0415 | 0.0764 | 7570.5477 |
| 0.5400 | 8913 | 29 | 604 | 22 | 0.4314 | 0.0351 | 0.0650 | 7620.7149 |
| 0.5500 | 8918 | 24 | 606 | 20 | 0.4545 | 0.0319 | 0.0597 | 7637.9599 |
| 0.5600 | 8922 | 20 | 609 | 17 | 0.4595 | 0.0272 | 0.0513 | 7669.3144 |
| 0.5700 | 8924 | 18 | 610 | 16 | 0.4706 | 0.0256 | 0.0485 | 7678.7207 |
| 0.5800 | 8925 | 17 | 610 | 16 | 0.4848 | 0.0256 | 0.0486 | 7677.1530 |
| 0.5900 | 8926 | 16 | 612 | 14 | 0.4667 | 0.0224 | 0.0427 | 7700.6689 |
| 0.6000 | 8929 | 13 | 612 | 14 | 0.5185 | 0.0224 | 0.0429 | 7695.9657 |
| 0.6100 | 8931 | 11 | 612 | 14 | 0.5600 | 0.0224 | 0.0430 | 7692.8303 |
| 0.6200 | 8934 | 8 | 615 | 11 | 0.5789 | 0.0176 | 0.0341 | 7725.7525 |
| 0.6300 | 8934 | 8 | 619 | 7 | 0.4667 | 0.0112 | 0.0218 | 7775.9197 |
| 0.6400 | 8935 | 7 | 619 | 7 | 0.5000 | 0.0112 | 0.0219 | 7774.3520 |
| 0.6500 | 8935 | 7 | 619 | 7 | 0.5000 | 0.0112 | 0.0219 | 7774.3520 |
| 0.6600 | 8935 | 7 | 620 | 6 | 0.4615 | 0.0096 | 0.0188 | 7786.8938 |
| 0.6700 | 8935 | 7 | 621 | 5 | 0.4167 | 0.0080 | 0.0157 | 7799.4356 |
| 0.6800 | 8936 | 6 | 621 | 5 | 0.4545 | 0.0080 | 0.0157 | 7797.8679 |
| 0.6900 | 8936 | 6 | 621 | 5 | 0.4545 | 0.0080 | 0.0157 | 7797.8679 |
| 0.7000 | 8937 | 5 | 621 | 5 | 0.5000 | 0.0080 | 0.0157 | 7796.3002 |
| 0.7100 | 8938 | 4 | 621 | 5 | 0.5556 | 0.0080 | 0.0157 | 7794.7324 |
| 0.7200 | 8938 | 4 | 622 | 4 | 0.5000 | 0.0064 | 0.0126 | 7807.2742 |
| 0.7300 | 8938 | 4 | 622 | 4 | 0.5000 | 0.0064 | 0.0126 | 7807.2742 |
| 0.7400 | 8939 | 3 | 622 | 4 | 0.5714 | 0.0064 | 0.0126 | 7805.7065 |
| 0.7500 | 8939 | 3 | 622 | 4 | 0.5714 | 0.0064 | 0.0126 | 7805.7065 |
| 0.7600 | 8940 | 2 | 622 | 4 | 0.6667 | 0.0064 | 0.0127 | 7804.1388 |
| 0.7700 | 8940 | 2 | 622 | 4 | 0.6667 | 0.0064 | 0.0127 | 7804.1388 |
| 0.7800 | 8940 | 2 | 622 | 4 | 0.6667 | 0.0064 | 0.0127 | 7804.1388 |
| 0.7900 | 8941 | 1 | 623 | 3 | 0.7500 | 0.0048 | 0.0095 | 7815.1129 |
| 0.8000 | 8941 | 1 | 623 | 3 | 0.7500 | 0.0048 | 0.0095 | 7815.1129 |
| 0.8100 | 8941 | 1 | 623 | 3 | 0.7500 | 0.0048 | 0.0095 | 7815.1129 |
| 0.8200 | 8941 | 1 | 623 | 3 | 0.7500 | 0.0048 | 0.0095 | 7815.1129 |
| 0.8300 | 8942 | 0 | 623 | 3 | 1.0000 | 0.0048 | 0.0095 | 7813.5452 |
| 0.8400 | 8942 | 0 | 623 | 3 | 1.0000 | 0.0048 | 0.0095 | 7813.5452 |
| 0.8500 | 8942 | 0 | 623 | 3 | 1.0000 | 0.0048 | 0.0095 | 7813.5452 |
| 0.8600 | 8942 | 0 | 623 | 3 | 1.0000 | 0.0048 | 0.0095 | 7813.5452 |
| 0.8700 | 8942 | 0 | 624 | 2 | 1.0000 | 0.0032 | 0.0064 | 7826.0870 |
| 0.8800 | 8942 | 0 | 624 | 2 | 1.0000 | 0.0032 | 0.0064 | 7826.0870 |
| 0.8900 | 8942 | 0 | 625 | 1 | 1.0000 | 0.0016 | 0.0032 | 7838.6288 |
| 0.9000 | 8942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9100 | 8942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9200 | 8942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9300 | 8942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9400 | 8942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9500 | 8942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |

</details>
<!-- END AUTO:threshold -->

**Reading (draft):** a missed cancellation costs 8 times as much as a
confirmation call (120 vs 15), so the cost-optimal threshold is far below 0.5.
Flagging an order pays off once its probability of cancelling is above
roughly 15 / (120 + 15), which is about 0.11. The sweep on training
out-of-fold probabilities lands at 0.12, close to that theory. On the test
set, the 0.12 threshold catches more than half of the cancellations and cuts
the cost per 1,000 orders by about a quarter compared with the default 0.5
threshold.

## 7. Explanation with SHAP

<!-- BEGIN AUTO:shap -->
XGBoost (approach e) refitted on the whole training set; `shap.TreeExplainer` on the 2,392 preprocessed test rows.

**Global importance: top five features by mean |SHAP| (log-odds units)**

| feature | mean_abs_shap |
|---|---|
| num__rider_load | 0.4865 |
| num__distance_km | 0.4576 |
| num__order_value_inr | 0.4418 |
| cat__payment_mode_cod | 0.4233 |
| num__promo_used | 0.2598 |

**Three test orders** (contributions in log-odds; + pushes towards cancellation)

| order | order_id | P(cancel) | base value (log-odds) | top1 | top2 | top3 | base + sum(SHAP) | raw margin |
|---|---|---|---|---|---|---|---|---|
| highest risk | 107570 | 0.9521 | -0.0003 | cat__weather_heavy_rain (+0.851) | num__distance_km (+0.848) | cat__payment_mode_cod (+0.553) | 2.9888 | 2.9888 |
| near the median | 108091 | 0.2764 | -0.0003 | num__distance_km (+1.329) | num__rating (-0.959) | num__order_value_inr (-0.345) | -0.9622 | -0.9622 |
| lowest risk | 104266 | 0.0016 | -0.0003 | num__avg_prep_min (-1.680) | num__rider_load (-1.301) | num__promo_used (-1.106) | -6.4457 | -6.4457 |

Raw inputs of those orders:

| order_id | distance_km | rider_load | weather | payment_mode | order_value_inr | promo_used | cancelled |
|---|---|---|---|---|---|---|---|
| 107570 | 10.6600 | 3.0000 | heavy_rain | cod | 1353.0000 | 0 | 1 |
| 108091 | 12.1800 | 2.0000 | clear | card | 312.0000 | 0 | 0 |
| 104266 | nan | 0.0000 | clear | wallet | 919.0000 | 1 | 0 |

Additivity `base value + sum(SHAP) == predict(X, output_margin=True)` asserted within 1e-4 for all three orders.
<!-- END AUTO:shap -->

**Plain-language explanations (draft, rewrite in your own words):**
- **Highest risk (order 107570, 95%):** a cash-on-delivery order travelling
  over 10 km in heavy rain with a busy rider. Heavy rain, the long distance and
  COD each push the risk up strongly, so ops should call this customer
  before dispatching.
- **Near the median (order 108091, 28%):** the 12 km distance raises the risk,
  but a highly rated restaurant, a card payment and a small basket pull it back
  down, so this is a medium-risk order that can be watched rather than called.
- **Lowest risk (order 104266, 0.2%):** a promo-code wallet order to a
  rider with no other orders, from a quick kitchen. Every main factor points
  towards completion, so no action is needed.

## 8. Saved pipeline

<!-- BEGIN AUTO:artefact -->
- `models/cancel_pipeline.joblib` (3.5 KB): (a) logistic regression, default, refitted on all training rows; steps `features` -> `prep` -> `model`; the first step is `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.
- `models/cancel_threshold.json`: threshold 0.12.
- As with every pickle, load it only from a trusted source.
<!-- END AUTO:artefact -->
