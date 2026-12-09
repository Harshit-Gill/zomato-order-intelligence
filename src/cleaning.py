"""Cleaning, validation, outlier flagging and imputation for orders.csv (Part A).

Functions
---------
load_raw_orders()          read data/orders.csv exactly as the brief prescribes
missing_cells(df)          the audit's missing-value count (4 columns)
clean_orders(df)           the four cleaning steps, returns (clean_df, step_log)
validate_clean_orders(df)  plain `assert` checks that fail loudly
flag_outliers(train, test) IQR fences learned on train, applied to both
impute_train_test(train, test)  medians / mode learned on train, applied to both
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_VALUES = ["clear", "rain", "heavy_rain"]

# The four columns whose missing cells are counted in the cleaning log.
AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
# Numeric columns that can still contain missing values after cleaning.
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]

TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw_orders(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw file.

    keep_default_na=False stops pandas from turning the text "NA" (in weather)
    into a missing value while reading; na_values=[""] still turns genuinely
    empty cells into NaN. This way cleaning step 2 is the step that converts
    "NA", and the log shows the missing count rise there.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame) -> int:
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[AUDIT_COLS].isna().sum().sum())


def _parse_value(v) -> float:
    """Turn 'INR 1,240' (text) or 1240.0 (number) into the float 1240.0."""
    if isinstance(v, str):
        v = v.replace("INR", "").replace(",", "").strip()
    return float(v)


def _parse_timestamps(s: pd.Series) -> pd.Series:
    """Parse the two timestamp formats, each with its own explicit format.

    Year-first strings look like 2026-03-07 19:45 and day-first strings like
    07/03/2026 19:45. We never let pandas guess (format="mixed" silently swaps
    day and month when the day is 12 or less).
    """
    s = s.astype(str).str.strip()
    day_first = s.str.contains("/", regex=False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[~day_first] = pd.to_datetime(s[~day_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df: pd.DataFrame):
    """Apply the four cleaning steps in order.

    Returns
    -------
    clean : DataFrame
    log   : list of dicts, one per stage (raw + 4 steps), with row and
            missing-cell counts, ready to print as the audit table.
    """
    log = [{"step": "0. raw file", "rows": len(df), "missing_cells": missing_cells(df)}]

    # Step 1: remove exact duplicate rows, keep the first occurrence.
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1. remove exact duplicates", "rows": len(df), "missing_cells": missing_cells(df)})

    # Step 2: standardise strings.
    df = df.copy()
    for col in ["city", "weather", "payment_mode"]:
        df[col] = df[col].astype(str).str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    # The text "NA" in weather becomes a true missing value (count goes up here).
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log.append({"step": "2. standardise strings", "rows": len(df), "missing_cells": missing_cells(df)})

    # Step 3: correct types.
    df["order_value_inr"] = df["order_value_inr"].map(_parse_value).astype(float)
    df["order_ts"] = _parse_timestamps(df["order_ts"])
    log.append({"step": "3. correct types", "rows": len(df), "missing_cells": missing_cells(df)})

    # Step 4: remove impossible values. A missing distance is NOT impossible
    # (NaN < 0 is False), so those rows stay and are imputed later.
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~impossible].reset_index(drop=True)
    log.append({"step": "4. remove impossible values", "rows": len(df), "missing_cells": missing_cells(df)})

    return df, log


def validate_clean_orders(df: pd.DataFrame) -> None:
    """Assertion checks that must hold after cleaning; any failure stops the run."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1 found"
    dist = df["distance_km"].dropna()
    assert (dist > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed order_ts found"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01 .. 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr has missing values"


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add is_value_outlier using IQR fences computed on the TRAINING set only.

    Rows are only flagged, never removed or capped: Part C needs the extreme
    baskets intact. Returns (train, test, info) where info holds the fences
    and the number of flagged rows in each set.
    """
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < low) | (d["order_value_inr"] > high)).astype(int)
    info = {"q1": q1, "q3": q3, "iqr": iqr, "low_fence": low, "high_fence": high,
            "train_flagged": int(train["is_value_outlier"].sum()),
            "test_flagged": int(test["is_value_outlier"].sum())}
    return train, test, info


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Fill missing values with statistics learned on the TRAINING set only.

    Numeric columns get the training median, weather gets the training mode.
    Returns (train_imputed, test_imputed, fill_values).
    """
    fill = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    fill["weather"] = train["weather"].mode().iloc[0]
    train_i, test_i = train.fillna(fill), test.fillna(fill)
    assert train_i.isna().sum().sum() == 0, "training set still has missing values"
    assert test_i.isna().sum().sum() == 0, "test set still has missing values"
    return train_i, test_i, fill
