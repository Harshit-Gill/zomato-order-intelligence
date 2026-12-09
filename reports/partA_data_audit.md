# Part A: Data foundation and statistical audit

> **Note to author (delete before submission):** every table between the
> `BEGIN AUTO` / `END AUTO` markers is written by
> `scripts/partA_clean_and_audit.py`, so re-running the script refreshes the
> numbers. The prose outside the markers is a draft: rewrite it in your own
> words and keep it in step with the numbers.

Reproduce with:

```
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

## 1. Cleaning log

`src/cleaning.py::clean_orders` applies four cleaning steps in order. The raw
file is loaded with `pd.read_csv("data/orders.csv", keep_default_na=False,
na_values=[""])`, so the text `NA` in `weather` survives loading and is turned
into a real missing value in step 2. "missing_cells" is the total of missing
cells across `distance_km`, `prep_time_min`, `rider_load` and `weather`.
Steps 5 and 6 come after the train/test split and are added for completeness
(rows are summed over train and test).

<!-- BEGIN AUTO:cleaning_log -->
| step | rows | missing_cells |
|---|---|---|
| 0. raw file | 12400 | 1245 |
| 1. remove exact duplicates | 12000 | 1200 |
| 2. standardise strings | 12000 | 1440 |
| 3. correct types | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. flag value outliers (train fences; rows kept) | 11960 | 1437 |
| 6. impute (train medians / mode) | 11960 | 0 |
<!-- END AUTO:cleaning_log -->

The counts change exactly where each step acts: step 1 drops the 400 exact
duplicates (and the 45 missing cells they carried), step 2 changes no rows but
adds 240 missing cells when the text `NA` becomes a real missing value, step 3
only changes types, and step 4 drops the 40 impossible rows (25 with zero items
and 15 with a negative distance; 3 of the dropped rows also had missing cells).
After step 4 every assertion in `validate_clean_orders` passes (no duplicates,
exactly five cities, items at least 1, positive distance where present, every
timestamp parsed and inside 1 Jan to 30 Apr 2026, numeric order value).
**Cleaned row count: 11,960.**

Why each timestamp format is parsed with its own format string: with
`format="mixed"`, a day-first string such as `07/03/2026` would be read as
7 March or 3 July depending on the library's guess, and nothing would warn us.
Splitting on the `/` character and giving each group its exact format removes
the guess.

## 2. Split, outlier flags and imputation

The cleaned orders are split **before** any statistic is computed. The IQR
fences, the medians and the mode are all learned from the training set and then
applied unchanged to the test set. `data/train.csv` and `data/test.csv` keep
their missing values (Part B imputes inside its pipelines);
`data/train_imputed.csv` and `data/test_imputed.csv` are fully imputed.

<!-- BEGIN AUTO:split_outliers -->
- Training rows: **9568**, test rows: **2392** (80/20, stratified on `cancelled`, seed 42).
- Cancellation rate: train 0.0654, test 0.0656.
- IQR fences on `order_value_inr`, computed on the training set only: Q1 = 404.0, Q3 = 1066.0, IQR = 662.0, fences = [-589.0, 2059.0].
- Rows flagged `is_value_outlier = 1`: **train 124**, **test 30** (kept, not removed or capped).
- Imputation values learned on the training set: `distance_km` = 3.56, `prep_time_min` = 18.2, `rider_load` = 2.0, `weather` = clear.
- Missing values after imputation: train 0, test 0.
<!-- END AUTO:split_outliers -->

The lower fence is negative, so only unusually large baskets are flagged. The
flagged rows are kept because Part C needs the extreme baskets to evaluate the
anomaly detectors.

## 3. Merge with restaurants and customers, and the NumPy check

The imputed training set is left-joined to `restaurants.csv` (indicator
`_merge_restaurant`) and then to `customers.csv` without its `city` column
(indicator `_merge_customer`), so there is no duplicate city column. Every
order matched in both joins.

<!-- BEGIN AUTO:merge_tables -->
Merged rows: 9568; `_merge_restaurant` values: {'both': 9568, 'left_only': 0, 'right_only': 0}; `_merge_customer` values: {'both': 9568, 'left_only': 0, 'right_only': 0}.

**(a) Mean delivery time, order count and cancellation rate by city and weather**

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

**(b) Percentage of orders with delivery_time_min above 60, by city**

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |

**NumPy check:** maximum absolute difference against pandas = 3.55e-15 for the per-city percentage and 1.42e-14 for the 5 x 3 mean matrix (both below 1e-6).
<!-- END AUTO:merge_tables -->

The NumPy version builds Boolean masks of shape (5, n) for city and (3, n) for
weather and combines them into a (5, 3, n) mask, so the sums and counts come
from axis operations rather than a loop over rows.

## 4. Exploratory analysis (training set only)

<!-- BEGIN AUTO:eda -->
**Skewness before and after a natural-log transform (training set)**

| column | skew_raw | skew_log |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

**Correlation of numeric features with delivery_time_min (training set, Pearson r; top 3 first)**

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |
| order_value_inr | 0.0210 |
| items | 0.0148 |
| promo_used | -0.0100 |

**Data-quality table** (counts on the 12,000 de-duplicated raw rows, except duplicates which are counted on the raw file)

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| Accuracy | orders with 0 items; orders with negative distance_km (-1.0) | 25 + 15 = 40 | step 4 (rows removed) |
| Completeness | empty distance_km / prep_time_min / rider_load cells; weather stored as the text NA | 1200 empty cells + 240 text NA | step 2 (NA -> missing); missing values left for train-only imputation after the split |
| Consistency | two date formats (DD/MM/YYYY); city case, spaces, 'Bangalore'; order value as text 'INR 1,240'; exact duplicate rows | 2400 dates, 1438 cities, 1200 values, 400 duplicates | step 1 (duplicates), step 2 (city), step 3 (dates, value) |
| Timeliness | timestamps outside 2026-01-01 .. 2026-04-30 23:59 or in the future | none found, 0 rows | step 3 (parsing makes the check possible; asserted after cleaning) |
<!-- END AUTO:eda -->

**Reading (draft, rewrite in your own words):** delivery time is moderately
right-skewed (about 0.72) and close to symmetric after a log transform. Order
value is extremely right-skewed (about 10.6) because of the injected very large
baskets; the log brings it down to about 0.67 but does not remove the long
tail. Distance is by far the strongest linear driver of delivery time
(r about 0.78), followed by preparation time and rider load. Basket size and
value barely relate to delivery time.

## 5. Hypothesis tests (imputed training set, significance level 0.05)

<!-- BEGIN AUTO:hypothesis_tests -->
#### Test 1: clear vs rain delivery time

| sample (n=500) | Shapiro-Wilk W | p-value | mean | median |
|---|---|---|---|---|
| clear | 0.9619 | 4.314e-10 | 50.9910 | 49.5500 |
| rain | 0.9763 | 3.071e-07 | 57.2946 | 55.2500 |

Both samples normal at 0.05? **no** -> test used: **Mann-Whitney U test**.

| field | value |
|---|---|
| H0 | delivery time has the same distribution (location) in clear and rain weather |
| H1 | delivery time differs between clear and rain weather |
| test statistic | 158648.000 |
| p-value | 1.730e-13 |
| significance level | 0.05 |
| decision | reject H0 |

#### Test 2: delivery time across the five cities (Kruskal-Wallis H test)

| city | mean | median | count |
|---|---|---|---|
| Bengaluru | 54.114 | 52.400 | 1892 |
| Delhi | 53.734 | 52.000 | 1862 |
| Hyderabad | 53.510 | 51.500 | 1733 |
| Mumbai | 54.000 | 51.900 | 2119 |
| Pune | 54.169 | 52.500 | 1962 |

| field | value |
|---|---|
| H0 | delivery time has the same distribution in all five cities |
| H1 | at least one city differs |
| test statistic | 2.994 |
| p-value | 0.5589 |
| significance level | 0.05 |
| decision | fail to reject H0 |

#### Test 3: payment_mode vs cancelled (chi-square test of independence)

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

Cancellation rate by payment mode: card 0.0496, cod 0.1356, upi 0.0500, wallet 0.0417.

| field | value |
|---|---|
| H0 | payment mode and cancellation are independent |
| H1 | payment mode and cancellation are associated |
| test statistic | chi2 = 182.225 (dof = 3) |
| p-value | 2.917e-39 |
| significance level | 0.05 |
| decision | reject H0 |

#### Test 4: 95% confidence interval of mean delivery time

| n | mean (min) | std s (min) | 1.96 * s / sqrt(n) | 95% CI |
|---|---|---|---|---|
| 9568 | 53.917 | 14.557 | 0.292 | [53.625, 54.208] |
<!-- END AUTO:hypothesis_tests -->

**Interpretation (draft, rewrite in your own words):**

- **Test 1, choice of test.** The Shapiro-Wilk p-values of both 500-row
  samples are far below 0.05, so normality is rejected for both groups, and the
  rank-based Mann-Whitney U test is used instead of the t-test.
  **Decision:** rain orders take clearly longer than clear-weather orders
  (median about 55 vs 50 minutes), so the delivery-time estimate must account
  for the weather.
- **Test 2.** Because test 1 argued against normality, Kruskal-Wallis is used
  instead of ANOVA. **Decision:** no evidence that typical delivery time
  differs between the five cities (p about 0.56). For the business this means
  one ETA model can serve all cities, and city by itself is not a reason for a
  slower estimate. It does not prove the cities are identical, only that any
  difference is too small to detect with this data.
- **Test 3.** **Decision:** payment mode and cancellation are strongly
  associated. Cash-on-delivery orders are cancelled about 13.6 percent of the
  time against about 5 percent for the other modes. This association does
  not prove that paying by cash *causes* cancellation: COD customers may differ
  in other ways (basket value, distance, how committed they are to the order),
  and those confounders could drive both the choice of COD and the
  cancellation.
- **Test 4.** The 95 percent confidence interval for the mean delivery time is
  given in the table. **Correct interpretation:** if we repeated the sampling
  many times and built an interval this way each time, about 95 percent of
  those intervals would contain the true mean delivery time. It is *not* a 95
  percent chance that this particular interval contains it, and it is *not* a
  range covering 95 percent of individual orders.
- **Type I and Type II errors for test 1.** A Type I error would be
  concluding that rain changes delivery time when in reality it does not
  (we would pad rain ETAs for no reason). A Type II error would be concluding
  that rain makes no difference when it actually does (customers would get
  ETAs that are too optimistic on rainy days).

## 6. Training-only statement

The test files (`data/test.csv`, `data/test_imputed.csv`) were never used to
compute any median, mode, outlier fence, skewness, correlation or test
statistic. In `scripts/partA_clean_and_audit.py` the split is the first step
after cleaning, `flag_outliers` and `impute_train_test` take their statistics
from the `train` argument only, and the EDA and hypothesis tests read only
`train_imp`.
