"""Part A: clean, validate, split, flag outliers, impute, audit and test hypotheses.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Reads  data/orders.csv, data/restaurants.csv, data/customers.csv
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
       and the generated tables inside reports/partA_data_audit.md

Rule followed throughout: the data are split FIRST. Every fence, median,
mode, skewness, correlation and test statistic below is computed on the
training set only. The test set is only transformed, never learned from.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, WEATHER_VALUES, clean_orders, flag_outliers,
                          impute_train_test, load_raw_orders, validate_clean_orders)
from src.report_utils import md_table, write_auto_section

SEED = 42
REPORT = "reports/partA_data_audit.md"
ALPHA = 0.05


def fmt_p(p: float) -> str:
    """Show a p-value readably (scientific notation when it is tiny)."""
    return f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"


# --------------------------------------------------------------------------
# 1-3. Load, clean, validate
# --------------------------------------------------------------------------
raw = load_raw_orders()
clean, log = clean_orders(raw)
validate_clean_orders(clean)  # plain asserts: the script stops here if any fails
print(f"Cleaned row count: {len(clean)}  (all cleaning assertions passed)")

# --------------------------------------------------------------------------
# Data-quality evidence, counted on the de-duplicated raw rows (before steps 2-4)
# so that each defect is counted once per real order.
# --------------------------------------------------------------------------
dedup = raw.drop_duplicates().reset_index(drop=True)
city_raw = dedup["city"].astype(str)
dq_counts = {
    "items_zero": int((dedup["items"] == 0).sum()),
    "negative_distance": int((dedup["distance_km"] < 0).sum()),
    "na_numeric": int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()),
    "weather_text_na": int((dedup["weather"].astype(str) == "NA").sum()),
    "day_first_dates": int(dedup["order_ts"].astype(str).str.contains("/").sum()),
    "city_variants": int((~city_raw.isin(CITIES)).sum()),
    "value_as_text": int(dedup["order_value_inr"].astype(str).str.startswith("INR").sum()),
    "duplicates": int(raw.duplicated().sum()),
    "ts_outside_window": int((~clean["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")).sum()),
    "ts_in_future": int((clean["order_ts"] > pd.Timestamp("2026-12-20")).sum()),
}

# --------------------------------------------------------------------------
# 4. Split FIRST (80/20, stratified on cancelled, seed 42), then outliers and imputation
# --------------------------------------------------------------------------
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, out_info = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print(f"Split: train {len(train)} rows, test {len(test)} rows | "
      f"cancel rate train {train.cancelled.mean():.4f}, test {test.cancelled.mean():.4f}")
print(f"Outlier fences (train IQR): [{out_info['low_fence']:.1f}, {out_info['high_fence']:.1f}] | "
      f"flagged train {out_info['train_flagged']}, test {out_info['test_flagged']}")

train_imp, test_imp, fill_values = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print(f"Imputation values (from train): {fill_values} | missing after: "
      f"train {int(train_imp.isna().sum().sum())}, test {int(test_imp.isna().sum().sum())}")

# --------------------------------------------------------------------------
# 5. Merge the imputed training set with restaurants and customers
# --------------------------------------------------------------------------
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns=["city"])  # avoid a second city column
merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] != "left_only").all(), "orders with unknown restaurant_id"
assert (merged["_merge_customer"] != "left_only").all(), "orders with unknown customer_id"
assert len(merged) == len(train_imp), "merge changed the row count"
print(f"Merge OK: {len(merged)} rows, no left_only rows in either indicator")

# (a) mean ETA, order count and cancel rate by city x weather
by_city_weather = (merged.groupby(["city", "weather"])
                   .agg(mean_delivery_min=("delivery_time_min", "mean"),
                        orders=("order_id", "count"),
                        cancel_rate=("cancelled", "mean"))
                   .reset_index())
# (b) % of orders slower than 60 minutes, per city
pct_over_60 = (merged.groupby("city")["delivery_time_min"]
               .apply(lambda s: 100 * (s > 60).mean())
               .rename("pct_over_60_min").reset_index())

# --------------------------------------------------------------------------
# 6. NumPy re-computation without row loops, compared with pandas
# --------------------------------------------------------------------------
eta = train_imp["delivery_time_min"].to_numpy()
city = train_imp["city"].to_numpy()
weather = train_imp["weather"].to_numpy()
cities = np.array(sorted(CITIES))          # same order as pandas groupby (alphabetical)
weathers = np.array(sorted(WEATHER_VALUES))

# Boolean masks of shape (5, n) and (3, n): one row per city / weather value.
city_mask = city[None, :] == cities[:, None]
weather_mask = weather[None, :] == weathers[:, None]

# (a) % over 60 per city: count of (city & slow) / count of city
slow = eta > 60
np_pct = 100 * (city_mask & slow[None, :]).sum(axis=1) / city_mask.sum(axis=1)

# (b) 5x3 mean matrix: joint mask (5, 3, n); sum of eta / count in each cell
joint = city_mask[:, None, :] & weather_mask[None, :, :]
np_mean = (joint * eta[None, None, :]).sum(axis=2) / joint.sum(axis=2)

pd_pct = pct_over_60.set_index("city").loc[cities, "pct_over_60_min"].to_numpy()
pd_mean = (by_city_weather.pivot(index="city", columns="weather", values="mean_delivery_min")
           .loc[cities, weathers].to_numpy())
diff_pct = float(np.abs(np_pct - pd_pct).max())
diff_mean = float(np.abs(np_mean - pd_mean).max())
assert diff_pct < 1e-6 and diff_mean < 1e-6, "NumPy and pandas disagree"
print(f"NumPy vs pandas max abs difference: pct_over_60 {diff_pct:.2e}, mean matrix {diff_mean:.2e}")

# --------------------------------------------------------------------------
# 7. Exploratory analysis (training set only)
# --------------------------------------------------------------------------
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({"column": col,
                      "skew_raw": float(stats.skew(train_imp[col])),
                      "skew_log": float(stats.skew(np.log(train_imp[col])))})
skew_df = pd.DataFrame(skew_rows)

# Correlation of every numeric candidate feature with the ETA target.
# Identifiers, the target, the other outcomes and our own flag are excluded.
exclude = {"order_id", "customer_id", "restaurant_id", "delivery_time_min",
           "cancelled", "refund_issued", "is_value_outlier"}
num_cols = [c for c in train_imp.select_dtypes("number").columns if c not in exclude]
corr = (train_imp[num_cols].corrwith(train_imp["delivery_time_min"])
        .rename("pearson_r").reset_index().rename(columns={"index": "feature"}))
corr["abs_r"] = corr["pearson_r"].abs()
corr = corr.sort_values("abs_r", ascending=False).reset_index(drop=True)
top3 = corr.head(3)[["feature", "pearson_r"]]
print("Top-3 correlated with delivery_time_min:",
      ", ".join(f"{r.feature} {r.pearson_r:.3f}" for r in top3.itertuples()))

# --------------------------------------------------------------------------
# 8. Hypothesis tests (imputed training set)
# --------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
clear_all = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"].to_numpy()
rain_all = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"].to_numpy()
clear_s = rng.choice(clear_all, 500, replace=False)
rain_s = rng.choice(rain_all, 500, replace=False)

# Test 1: Shapiro-Wilk on each sample, then t-test or Mann-Whitney
sw_clear = stats.shapiro(clear_s)
sw_rain = stats.shapiro(rain_s)
both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA
if both_normal:
    t1_name = "Independent two-sample t-test (Welch)"
    t1 = stats.ttest_ind(rain_s, clear_s, equal_var=False)
else:
    t1_name = "Mann-Whitney U test"
    t1 = stats.mannwhitneyu(rain_s, clear_s, alternative="two-sided")
print(f"Test 1: Shapiro p clear={fmt_p(sw_clear.pvalue)}, rain={fmt_p(sw_rain.pvalue)} -> {t1_name}: "
      f"stat={t1.statistic:.2f}, p={fmt_p(t1.pvalue)}")

# Test 2: five cities, ANOVA or Kruskal-Wallis depending on test 1's normality result
city_groups = [train_imp.loc[train_imp.city == c, "delivery_time_min"].to_numpy() for c in sorted(CITIES)]
if both_normal:
    t2_name = "One-way ANOVA"
    t2 = stats.f_oneway(*city_groups)
else:
    t2_name = "Kruskal-Wallis H test"
    t2 = stats.kruskal(*city_groups)
city_means = train_imp.groupby("city")["delivery_time_min"].agg(["mean", "median", "count"]).reset_index()
print(f"Test 2: {t2_name}: stat={t2.statistic:.3f}, p={fmt_p(t2.pvalue)}")

# Test 3: chi-square test of independence, payment_mode x cancelled
observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2, chi_p, chi_dof, expected = stats.chi2_contingency(observed)
expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
cancel_by_pay = train_imp.groupby("payment_mode")["cancelled"].mean()
print(f"Test 3: chi2={chi2:.2f}, dof={chi_dof}, p={fmt_p(chi_p)}")

# Test 4: 95% confidence interval of the mean ETA
x = train_imp["delivery_time_min"].to_numpy()
n, xbar, s = len(x), float(x.mean()), float(x.std(ddof=1))
half = 1.96 * s / np.sqrt(n)
ci_low, ci_high = xbar - half, xbar + half
print(f"Test 4: mean ETA {xbar:.3f} min, 95% CI [{ci_low:.3f}, {ci_high:.3f}] (n={n})")

# --------------------------------------------------------------------------
# Write the generated sections of the report
# --------------------------------------------------------------------------
log_df = pd.DataFrame(log)
log_df.loc[len(log_df)] = {"step": "5. flag value outliers (train fences; rows kept)",
                           "rows": len(train) + len(test),
                           "missing_cells": int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                                                + test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())}
log_df.loc[len(log_df)] = {"step": "6. impute (train medians / mode)",
                           "rows": len(train_imp) + len(test_imp),
                           "missing_cells": int(train_imp[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                                                + test_imp[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())}
write_auto_section(REPORT, "cleaning_log", md_table(log_df))

write_auto_section(REPORT, "split_outliers", "\n".join([
    f"- Training rows: **{len(train)}**, test rows: **{len(test)}** (80/20, stratified on `cancelled`, seed 42).",
    f"- Cancellation rate: train {train.cancelled.mean():.4f}, test {test.cancelled.mean():.4f}.",
    f"- IQR fences on `order_value_inr`, computed on the training set only: Q1 = {out_info['q1']:.1f}, "
    f"Q3 = {out_info['q3']:.1f}, IQR = {out_info['iqr']:.1f}, fences = [{out_info['low_fence']:.1f}, {out_info['high_fence']:.1f}].",
    f"- Rows flagged `is_value_outlier = 1`: **train {out_info['train_flagged']}**, **test {out_info['test_flagged']}** (kept, not removed or capped).",
    f"- Imputation values learned on the training set: "
    + ", ".join(f"`{k}` = {v if isinstance(v, str) else round(v, 3)}" for k, v in fill_values.items()) + ".",
    f"- Missing values after imputation: train {int(train_imp.isna().sum().sum())}, test {int(test_imp.isna().sum().sum())}.",
]))

write_auto_section(REPORT, "merge_tables", "\n\n".join([
    f"Merged rows: {len(merged)}; `_merge_restaurant` values: {merged['_merge_restaurant'].value_counts().to_dict()}; "
    f"`_merge_customer` values: {merged['_merge_customer'].value_counts().to_dict()}.",
    "**(a) Mean delivery time, order count and cancellation rate by city and weather**",
    md_table(by_city_weather, floatfmt="{:.3f}"),
    "**(b) Percentage of orders with delivery_time_min above 60, by city**",
    md_table(pct_over_60, floatfmt="{:.3f}"),
    f"**NumPy check:** maximum absolute difference against pandas = {diff_pct:.2e} for the per-city percentage "
    f"and {diff_mean:.2e} for the 5 x 3 mean matrix (both below 1e-6).",
]))

dq = pd.DataFrame([
    {"dimension": "Accuracy", "defect found": "orders with 0 items; orders with negative distance_km (-1.0)",
     "rows affected": f"{dq_counts['items_zero']} + {dq_counts['negative_distance']} = {dq_counts['items_zero'] + dq_counts['negative_distance']}",
     "fixed by": "step 4 (rows removed)"},
    {"dimension": "Completeness", "defect found": "empty distance_km / prep_time_min / rider_load cells; weather stored as the text NA",
     "rows affected": f"{dq_counts['na_numeric']} empty cells + {dq_counts['weather_text_na']} text NA",
     "fixed by": "step 2 (NA -> missing); missing values left for train-only imputation after the split"},
    {"dimension": "Consistency", "defect found": "two date formats (DD/MM/YYYY); city case, spaces, 'Bangalore'; order value as text 'INR 1,240'; exact duplicate rows",
     "rows affected": f"{dq_counts['day_first_dates']} dates, {dq_counts['city_variants']} cities, {dq_counts['value_as_text']} values, {dq_counts['duplicates']} duplicates",
     "fixed by": "step 1 (duplicates), step 2 (city), step 3 (dates, value)"},
    {"dimension": "Timeliness", "defect found": "timestamps outside 2026-01-01 .. 2026-04-30 23:59 or in the future",
     "rows affected": f"none found, {dq_counts['ts_outside_window'] + dq_counts['ts_in_future']} rows",
     "fixed by": "step 3 (parsing makes the check possible; asserted after cleaning)"},
])
write_auto_section(REPORT, "eda", "\n\n".join([
    "**Skewness before and after a natural-log transform (training set)**",
    md_table(skew_df),
    "**Correlation of numeric features with delivery_time_min (training set, Pearson r; top 3 first)**",
    md_table(corr[["feature", "pearson_r"]]),
    "**Data-quality table** (counts on the 12,000 de-duplicated raw rows, except duplicates which are counted on the raw file)",
    md_table(dq),
]))

t1_rows = pd.DataFrame([
    {"sample (n=500)": "clear", "Shapiro-Wilk W": sw_clear.statistic, "p-value": fmt_p(sw_clear.pvalue),
     "mean": clear_s.mean(), "median": float(np.median(clear_s))},
    {"sample (n=500)": "rain", "Shapiro-Wilk W": sw_rain.statistic, "p-value": fmt_p(sw_rain.pvalue),
     "mean": rain_s.mean(), "median": float(np.median(rain_s))},
])
write_auto_section(REPORT, "hypothesis_tests", "\n\n".join([
    "#### Test 1: clear vs rain delivery time",
    md_table(t1_rows),
    f"Both samples normal at 0.05? **{'yes' if both_normal else 'no'}** -> test used: **{t1_name}**.",
    f"| field | value |\n|---|---|\n| H0 | delivery time has the same distribution (location) in clear and rain weather |\n"
    f"| H1 | delivery time differs between clear and rain weather |\n"
    f"| test statistic | {t1.statistic:.3f} |\n| p-value | {fmt_p(t1.pvalue)} |\n| significance level | 0.05 |\n"
    f"| decision | {'reject H0' if t1.pvalue < ALPHA else 'fail to reject H0'} |",
    f"#### Test 2: delivery time across the five cities ({t2_name})",
    md_table(city_means, floatfmt="{:.3f}"),
    f"| field | value |\n|---|---|\n| H0 | delivery time has the same distribution in all five cities |\n"
    f"| H1 | at least one city differs |\n| test statistic | {t2.statistic:.3f} |\n| p-value | {fmt_p(t2.pvalue)} |\n"
    f"| significance level | 0.05 |\n| decision | {'reject H0' if t2.pvalue < ALPHA else 'fail to reject H0'} |",
    "#### Test 3: payment_mode vs cancelled (chi-square test of independence)",
    "Observed frequencies:", md_table(observed.reset_index()),
    "Expected frequencies under independence:", md_table(expected_df.reset_index(), floatfmt="{:.1f}"),
    "Cancellation rate by payment mode: " + ", ".join(f"{k} {v:.4f}" for k, v in cancel_by_pay.items()) + ".",
    f"| field | value |\n|---|---|\n| H0 | payment mode and cancellation are independent |\n"
    f"| H1 | payment mode and cancellation are associated |\n| test statistic | chi2 = {chi2:.3f} (dof = {chi_dof}) |\n"
    f"| p-value | {fmt_p(chi_p)} |\n| significance level | 0.05 |\n| decision | {'reject H0' if chi_p < ALPHA else 'fail to reject H0'} |",
    "#### Test 4: 95% confidence interval of mean delivery time",
    f"| n | mean (min) | std s (min) | 1.96 * s / sqrt(n) | 95% CI |\n|---|---|---|---|---|\n"
    f"| {n} | {xbar:.3f} | {s:.3f} | {half:.3f} | [{ci_low:.3f}, {ci_high:.3f}] |",
]))
print(f"Report tables written to {REPORT}")
