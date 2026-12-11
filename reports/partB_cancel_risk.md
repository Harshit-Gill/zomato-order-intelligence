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

_To be completed on 12 Dec._

## 6. Threshold tuning by business cost

_To be completed on 12 Dec._

## 7. Explanation with SHAP

_To be completed on 12 Dec._

## 8. Saved pipeline

_To be completed on 12 Dec._
