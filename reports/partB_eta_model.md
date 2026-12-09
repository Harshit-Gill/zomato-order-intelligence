# Part B, Stage 1: Delivery-time (ETA) regression

> **Note to author (delete before submission):** tables between the
> `BEGIN AUTO` / `END AUTO` markers are written by `scripts/partB_eta.py`.
> The prose outside them is a draft: rewrite it in your own words.

Reproduce with `PYTHONPATH=. python scripts/partB_eta.py` (after Part A).

## 1. Problem framing

**Business brief:** "show customers a delivery time they can trust."
**ML problem:** supervised **regression**. For each order, predict
`delivery_time_min` (minutes from order to delivery) from information available
when the order is placed. **Success metric:** RMSE in minutes on the held-out
test set (it punishes large misses, which are what break customer trust). MAE
is reported alongside because it reads as "typical error".
**Baseline:** predict the training-set mean for every order.

<!-- BEGIN AUTO:baseline -->
- Training mean delivery time: **53.917 min**.
- Baseline test RMSE (predict the training mean for every order): **14.750 min** (reporting figure).
- Success criterion: final test RMSE at most **10.325 min** (30% below the baseline).
<!-- END AUTO:baseline -->

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` is the first step of every
saved pipeline, wrapped as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`.
It (a) joins `restaurants.csv` (cuisine, rating, avg_prep_min, price_tier),
(b) extracts the hour and a peak-hour flag (hours 19 to 21), (c) encodes the
hour cyclically with sine and cosine, (d) frequency-encodes `restaurant_id`
from `freq_counts` (unknown id = 0), and (e) adds the interaction
`distance_x_rain` (distance times a rain-or-heavy-rain indicator) and the
binned `distance_band` (short up to 3 km, medium up to 7 km, long beyond).

`freq_counts = train["restaurant_id"].value_counts().to_dict()` is computed once
on the whole training set. It uses no target, so it cannot leak the label, and
because it is stored inside the pipeline it is never recomputed from new data.
After that step a `ColumnTransformer` does median imputation and scaling for
numeric features, and constant ("missing") imputation and one-hot encoding
(`handle_unknown="ignore"`) for categorical ones. Everything is fitted on
training data only, inside each CV fold. Linear-family models use
`OneHotEncoder(drop="first")`; trees keep every dummy.

<!-- BEGIN AUTO:rank -->
Linear-family design matrix: 9568 rows x 31 columns; `np.linalg.matrix_rank` with an intercept column = **32**, columns + 1 = **32** (full column rank).
<!-- END AUTO:rank -->

**Leakage register**

| column of orders.csv | used? | reason |
|---|---|---|
| `order_id` | excluded | an arbitrary identifier; no causal link to delivery time, and the model would just memorise it |
| `customer_id` | excluded | an identifier (personal data); customer behaviour is not needed for ETA |
| `delivery_time_min` | excluded | it is the target itself |
| `cancelled` | excluded | an outcome known only after the order ends |
| `refund_issued` | excluded | recorded after the outcome (and is 1 for every cancellation) |
| `order_ts` | used only through derived hour, peak flag and sin/cos | the raw timestamp would not generalise to future dates |
| `restaurant_id` | used only through `restaurant_freq` and the restaurant join | raw ids are arbitrary numbers |
| `prep_time_min` | **excluded (decision)** | it is the kitchen's *actual* preparation time, which is only known once the food is ready, i.e. after the ETA is shown. The restaurant's historical `avg_prep_min` is known in advance and is used instead. |
| `rider_load` | **kept (decision)** | the dispatch system knows how many orders are already assigned to riders at the moment the order is placed, so it is available when the estimate is shown |
| `is_value_outlier` (added in Part A) | excluded | an audit flag, not a business input |
| city, items, order_value_inr, distance_km, weather, payment_mode, promo_used | used | all known when the order is placed |

The Part E serving feature list follows this register.

## 3. Linear regression and k-nearest neighbours

<!-- BEGIN AUTO:linear_knn -->
**Three largest linear-regression coefficients (full training set; numeric features standardised, so a numeric coefficient is minutes per one standard deviation)**

| feature | coef_min |
|---|---|
| cat__weather_heavy_rain | 13.989 |
| num__distance_km | 11.100 |
| cat__weather_rain | 5.915 |

Baseline (dropped) category of each one-hot variable: `city` = Bengaluru, `weather` = clear, `payment_mode` = card, `cuisine` = Biryani, `distance_band` = long.

Training standard deviation of distance_km (non-missing): 2.765 km.

**kNN: mean 5-fold CV RMSE per k (training set)**

| k | mean_cv_rmse | std_cv_rmse |
|---|---|---|
| 3 | 8.1171 | 0.2086 |
| 5 | 7.7155 | 0.2167 |
| 7 | 7.5271 | 0.2341 |
| 9 | 7.4440 | 0.2430 |
| 11 | 7.4227 | 0.2632 |
| 13 | 7.4054 | 0.2563 |
| 15 | 7.4040 | 0.2502 |
| 17 | 7.4149 | 0.2469 |
| 19 | 7.4285 | 0.2473 |
| 21 | 7.4472 | 0.2375 |
| 23 | 7.4643 | 0.2411 |
| 25 | 7.4864 | 0.2358 |
| 27 | 7.5034 | 0.2354 |
| 29 | 7.5194 | 0.2390 |
| 31 | 7.5392 | 0.2368 |

Chosen k = **15**.
<!-- END AUTO:linear_knn -->

**Reading the coefficients (draft):** compared with the baseline category
*clear* weather, a *heavy_rain* order takes about 14 minutes longer and a
*rain* order about 6 minutes longer, all else equal. These are differences from
clear weather, not absolute times. `distance_km` is standardised, so its
coefficient of about 11.1 minutes is per one standard deviation (about 2.77 km),
which is roughly 4 minutes per extra kilometre. kNN is much worse than the
linear model because the target is close to additive in a few features, and
kNN wastes that structure by averaging neighbours in a 30-dimensional space.

## 4. Regularisation

<!-- BEGIN AUTO:regularisation -->
**Mean 5-fold CV RMSE over the penalty grid (alpha = 10 values from 1e-3 to 1e2, log-spaced)**

| alpha | lasso | ridge |
|---|---|---|
| 0.0010 | 5.3938 | 5.3943 |
| 0.0036 | 5.3928 | 5.3943 |
| 0.0129 | 5.3923 | 5.3943 |
| 0.0464 | 5.4139 | 5.3943 |
| 0.1668 | 5.5446 | 5.3943 |
| 0.5995 | 6.1736 | 5.3943 |
| 2.1544 | 7.6319 | 5.3942 |
| 7.7426 | 11.9280 | 5.3947 |
| 27.8256 | 14.5551 | 5.4018 |
| 100.0000 | 14.5551 | 5.4585 |

ElasticNet (alpha x l1_ratio):

| alpha | l1_ratio=0.2 | l1_ratio=0.5 | l1_ratio=0.8 |
|---|---|---|---|
| 0.0010 | 5.3944 | 5.3941 | 5.3939 |
| 0.0036 | 5.3989 | 5.3956 | 5.3935 |
| 0.0129 | 5.4408 | 5.4175 | 5.3990 |
| 0.0464 | 5.6222 | 5.5497 | 5.4656 |
| 0.1668 | 6.0321 | 5.9060 | 5.7478 |
| 0.5995 | 7.1867 | 6.7856 | 6.3846 |
| 2.1544 | 10.0286 | 9.4732 | 8.5433 |
| 7.7426 | 12.9743 | 13.1275 | 13.0256 |
| 27.8256 | 14.3403 | 14.5551 | 14.5551 |
| 100.0000 | 14.5551 | 14.5551 | 14.5551 |

Chosen penalties: ridge: {'model__alpha': np.float64(2.1544346900318843)} (CV RMSE 5.3942); lasso: {'model__alpha': np.float64(0.01291549665014884)} (CV RMSE 5.3923); elasticnet: {'model__alpha': np.float64(0.003593813663804626), 'model__l1_ratio': 0.8} (CV RMSE 5.3935).

Lasso sets **11** of 31 coefficients exactly to zero: `num__items`, `num__hour_sin`, `num__restaurant_freq`, `num__rating`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_North Indian`, `cat__cuisine_Pizza`.

ElasticNet sets 1 to zero; Ridge sets 0 to zero.
<!-- END AUTO:regularisation -->

**Why Lasso can zero coefficients and Ridge cannot (draft):** Lasso's L1
penalty (the sum of |coefficients|) has a corner at zero, so for a weak
feature the optimum sits exactly at 0: shrinking it to zero costs less penalty
than any small non-zero value gains in fit. Ridge's L2 penalty (the sum of
squared coefficients) is smooth at zero and only pushes coefficients *towards*
zero, so they become small but stay non-zero. A zeroed dummy (for example a
city) means "no different from the baseline category (Bengaluru)", which agrees
with the Part A Kruskal-Wallis result that city does not affect delivery time.

## 5. Tree ensembles

<!-- BEGIN AUTO:trees -->
| model | metric | value |
|---|---|---|
| random forest (200 trees, min_samples_leaf=10, fit on 80% part) | out-of-bag R2 | 0.8368 |
| same forest | R2 on ETA validation split | 0.8347 |
| same forest | R2 on test (reporting only) | 0.8317 |
| XGBoost (lr 0.03, depth 4) | best iteration (early stopping on ETA validation split, patience 100) | 295 |
| same XGBoost | validation RMSE at best iteration | 5.4997 |

**Top five random-forest features by impurity importance and by permutation importance (validation split)**

| rank | impurity_feature | impurity | permutation_feature | perm_increase_rmse |
|---|---|---|---|---|
| 1 | num__distance_km | 0.6956 | num__distance_km | 9.8778 |
| 2 | num__avg_prep_min | 0.1292 | num__avg_prep_min | 2.7857 |
| 3 | num__distance_x_rain | 0.0585 | num__distance_x_rain | 1.4041 |
| 4 | num__rider_load | 0.0273 | num__peak_hour | 0.6957 |
| 5 | num__peak_hour | 0.0245 | num__rider_load | 0.6700 |
<!-- END AUTO:trees -->

**OOB vs validation (draft):** the out-of-bag R2 and the validation R2 are
almost equal, so OOB is an honest estimate of out-of-sample performance (each
tree is scored on the rows its bootstrap sample left out).
**Why the two importance rankings can disagree:** impurity importance is
computed on the training data and favours continuous, high-cardinality features
that offer many split points. Permutation importance measures the real loss in
validation accuracy when a feature is shuffled. When features are correlated
(e.g. `distance_km` and `distance_x_rain`), each one also gets only part of the
credit. Here the top three agree, and only `rider_load` and `peak_hour` swap places.

## 6. Validation protocol, tuning and experiment tracking

- 5-fold `KFold(shuffle=True, random_state=42)` CV on the training set gives
  `cv_rmse_mean` and `cv_rmse_std` for each run.
- `val_rmse` comes from a fit on the 80 percent ETA fit part, scored on the
  20 percent ETA validation part, which is the same split used for the RF OOB
  comparison and the XGBoost early stopping.
- Exhaustive grid search: kNN (k = 3..31 odd) and Ridge/Lasso/ElasticNet
  (10 alphas; ElasticNet also 3 l1_ratios). Randomised search: XGBoost,
  20 sampled configurations. No `early_stopping_rounds` is set on any estimator
  inside CV: the early-stopping fit is a separate validation-split fit, and its
  best iteration is then fixed as `n_estimators` for run R10.
- The model with the lowest mean CV RMSE is chosen, refit on the full training
  set, and evaluated once on the test set (the FINAL row).

<!-- BEGIN AUTO:tuning -->
**Randomised search over XGBoost (20 sampled configurations, 5-fold CV), sorted by CV RMSE**

| subsample | reg_lambda | n_estimators | min_child_weight | max_depth | learning_rate | colsample_bytree | mean_cv_rmse |
|---|---|---|---|---|---|---|---|
| 1.0000 | 0.1000 | 800 | 5 | 2 | 0.0200 | 0.8000 | 5.4939 |
| 0.7000 | 10.0000 | 600 | 10 | 3 | 0.0200 | 1.0000 | 5.4981 |
| 0.8500 | 1.0000 | 600 | 1 | 3 | 0.0200 | 0.6000 | 5.5080 |
| 1.0000 | 1.0000 | 800 | 10 | 2 | 0.1000 | 0.6000 | 5.5271 |
| 0.8500 | 10.0000 | 800 | 10 | 2 | 0.1000 | 1.0000 | 5.5517 |
| 0.8500 | 1.0000 | 400 | 1 | 4 | 0.0500 | 0.6000 | 5.5558 |
| 0.7000 | 10.0000 | 400 | 1 | 4 | 0.0500 | 0.8000 | 5.5582 |
| 0.7000 | 1.0000 | 200 | 1 | 4 | 0.1000 | 0.8000 | 5.5864 |
| 0.8500 | 10.0000 | 800 | 1 | 6 | 0.0200 | 0.6000 | 5.6037 |
| 1.0000 | 1.0000 | 800 | 10 | 4 | 0.0500 | 0.6000 | 5.6183 |
| 0.7000 | 10.0000 | 600 | 10 | 3 | 0.1000 | 0.8000 | 5.6254 |
| 0.7000 | 1.0000 | 600 | 5 | 4 | 0.0500 | 0.8000 | 5.6262 |
| 0.8500 | 1.0000 | 400 | 1 | 5 | 0.0500 | 1.0000 | 5.6488 |
| 0.8500 | 0.1000 | 800 | 10 | 6 | 0.0200 | 1.0000 | 5.6706 |
| 0.7000 | 1.0000 | 200 | 5 | 6 | 0.1000 | 0.8000 | 5.7268 |
| 0.7000 | 10.0000 | 200 | 5 | 6 | 0.0200 | 0.6000 | 5.7546 |
| 0.8500 | 0.1000 | 600 | 1 | 4 | 0.1000 | 1.0000 | 5.7955 |
| 1.0000 | 1.0000 | 800 | 5 | 5 | 0.1000 | 0.8000 | 5.8888 |
| 0.8500 | 0.1000 | 200 | 5 | 3 | 0.0200 | 1.0000 | 6.0099 |
| 0.8500 | 0.1000 | 600 | 10 | 6 | 0.1000 | 1.0000 | 6.0329 |

**Experiment log** (`experiments/experiment_log.csv`; `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`)

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|
| R01 | baseline_mean | 14.5551 | 0.2913 | 14.3093 |  |  |  | predicts the training mean |
| R02 | linear_regression | 5.3943 | 0.1610 | 5.4098 |  |  |  | OLS, drop=first one-hot |
| R03 | knn_untuned | 7.7155 | 0.2167 | 7.6653 |  |  |  | sklearn default k |
| R04 | knn_gridsearch_best | 7.4040 | 0.2502 | 7.3134 |  |  |  | k from exhaustive grid 3..31 odd |
| R05 | ridge_gridsearch_best | 5.3942 | 0.1611 | 5.4086 |  |  |  | penalty chosen by exhaustive 5-fold grid |
| R06 | lasso_gridsearch_best | 5.3923 | 0.1623 | 5.3972 |  |  |  | penalty chosen by exhaustive 5-fold grid |
| R07 | elasticnet_gridsearch_best | 5.3935 | 0.1613 | 5.4039 |  |  |  | penalty chosen by exhaustive 5-fold grid |
| R08 | random_forest_leaf10 | 5.8677 | 0.1525 | 5.8181 |  |  |  | 200 trees, min_samples_leaf=10 |
| R09 | random_forest_leaf3_sqrt | 6.1404 | 0.1945 | 6.0286 |  |  |  | decorrelated trees variant |
| R10 | xgboost_early_stop_rounds | 5.5162 | 0.1751 | 5.4997 |  |  |  | n_estimators fixed to the early-stopping best iteration + 1 (no early stopping inside CV) |
| R11 | xgboost_default | 6.0318 | 0.1628 | 6.0700 |  |  |  | library defaults |
| R12 | xgboost_randomsearch_best | 5.4939 | 0.1775 | 5.4943 |  |  |  | best of 20 random configurations |
| FINAL | lasso_gridsearch_best | 5.3923 | 0.1623 | 5.3972 | 5.5593 | 4.1488 | 0.8579 | chosen = R06 (lowest cv_rmse_mean); refit on full train; val_rmse from the 80% fit |

**Result:** chosen model **lasso_gridsearch_best** (R06). FINAL test RMSE **5.559** min, MAE 4.149 min, R2 0.8579. That is a **62.3%** reduction from the baseline RMSE 14.750, so the 30% target is **met**.
<!-- END AUTO:tuning -->

**Comment (draft):** the linear family (OLS, Ridge, Lasso, ElasticNet) and the
tuned XGBoost all sit around 5.4 to 5.5 minutes CV RMSE. Their differences
are smaller than one fold standard deviation (about 0.16), so in practice they
tie. Lasso is chosen by the stated rule (lowest mean CV RMSE). It is also the
simplest and most explainable option: delivery time in this data is almost
additive in distance, weather, prep time, load and the peak hour, which a
linear model captures directly.

## 7. Residual and segment analysis (test set)

<!-- BEGIN AUTO:residuals -->
Test residuals (actual minus predicted): mean **0.013** min, standard deviation **5.559** min, MAE 4.149 min.

**RMSE by city (test)**

| city | orders | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.339 | -0.010 | 5.344 |
| Delhi | 450 | 5.429 | 0.182 | 5.432 |
| Hyderabad | 426 | 5.389 | -0.044 | 5.395 |
| Mumbai | 525 | 5.381 | 0.224 | 5.381 |
| Pune | 473 | 6.224 | -0.304 | 6.223 |

**RMSE by distance band (test)**: short = (0, 3] km, medium = (3, 7] km, long = above 7 km; rows with a missing distance_km are reported separately.

| band | orders | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| short | 950 | 4.354 | 0.110 | 4.355 |
| medium | 1021 | 4.937 | -0.158 | 4.937 |
| long | 330 | 6.280 | 0.195 | 6.286 |
| distance missing | 91 | 14.072 | 0.268 | 14.147 |
<!-- END AUTO:residuals -->

**Draft interpretation:**
- Residual mean is about 0, so the model is not systematically early or late.
- **The spread of errors grows with distance** (RMSE about 4.4 to 4.9 to 6.3
  minutes from short to long). The data's noise grows with distance, so a
  single-number ETA is less trustworthy for far orders. The app should show a
  range that widens with distance (for example "35 to 45 min" for long trips)
  rather than one exact number.
- Orders with a **missing distance** are by far the worst (RMSE about
  14 minutes). The pipeline fills them with the median distance, which throws
  away the strongest predictor.
- **In business language:** a typical estimate is off by about 4 minutes
  (MAE), and about two-thirds of orders land within about 5.5 minutes of the
  estimate.
- **Limitations:** the model is least reliable when the distance is unknown
  and, among known distances, for long trips (above 7 km). It also assumes
  conditions like those in Jan to Apr 2026 and has never seen, for example,
  festival-day demand or a new city.

## 8. Artefact

<!-- BEGIN AUTO:artefact -->
- File: `models/eta_pipeline.joblib` (3.4 KB, saved with `joblib.dump(..., compress=3)`).
- SHA-256: `c7aaa83b07648da64ee1ec95313387e09efabc48c87648b73a79d698e5165838`
- First pipeline step: `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` holding counts for 240 restaurants.
- Reloaded and used on the first five rows of `data/test.csv`: [49.94, 58.93, 57.41, 37.44, 58.08].
<!-- END AUTO:artefact -->

**Security note:** a joblib/pickle file can execute arbitrary code when
loaded. A model file must never be loaded from an untrusted source. Verify
the SHA-256 above before loading.
