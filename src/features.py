"""Feature engineering and preprocessing shared by Part B (ETA and cancel risk) and Part E (API).

The single most important rule here: training and serving must transform data
through exactly the same code. So every saved pipeline starts with

    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})

where freq_counts = {restaurant_id: number of TRAINING orders} is computed once
from data/train.csv. Because the dictionary lives inside the pickled pipeline,
it is never recomputed from new data at prediction time.

Leakage / availability decisions (see the leakage register in the reports):
  * prep_time_min  -> EXCLUDED. It is the kitchen's actual preparation time,
                      known only after the food is ready, i.e. after the ETA is
                      shown. The restaurant's historical avg_prep_min (from
                      restaurants.csv) is known in advance and is used instead.
  * rider_load     -> KEPT. The dispatch system knows how many orders are
                      already assigned to riders when the order is placed.
  * order_id, customer_id, delivery_time_min, cancelled, refund_issued,
    is_value_outlier, order_ts (raw) -> never used directly as features.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"

# Distance bands used for the binned feature (and for the Stage 1 error analysis).
DIST_BINS = [0, 3, 7, np.inf]
DIST_LABELS = ["short", "medium", "long"]

# Columns produced by build_features that the models use.
NUMERIC_FEATURES = [
    "distance_km", "rider_load", "items", "order_value_inr", "promo_used",
    "hour_sin", "hour_cos", "peak_hour", "restaurant_freq",
    "rating", "avg_prep_min", "price_tier", "distance_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Raw request / CSV columns that build_features needs as input.
RAW_INPUT_COLUMNS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr",
                     "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    """Read restaurants.csv once and keep it in memory (static reference data)."""
    return pd.read_csv(RESTAURANTS_PATH)[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]]


def compute_freq_counts(train: pd.DataFrame) -> dict:
    """{restaurant_id: number of training orders}. Uses no target, so computing it
    once on the whole training set does not leak the label."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Turn raw order rows into model features.

    (a) join restaurants.csv on restaurant_id
    (b) hour of day and a peak-hour flag (19:00 to 21:59, i.e. hours 19-21)
    (c) cyclical hour encoding with sine and cosine
    (d) frequency-encode restaurant_id using the TRAINING counts (unknown id -> 0)
    (e) an interaction (distance x rain indicator) and a binned distance
    Missing values are left as NaN; the imputers in the next pipeline step fill them.
    """
    out = df[RAW_INPUT_COLUMNS].copy()
    out = out.merge(_restaurants(), on="restaurant_id", how="left")

    ts = pd.to_datetime(out["order_ts"], format="ISO8601")  # cleaned data is always year-first ISO
    hour = ts.dt.hour
    out["peak_hour"] = hour.between(19, 21).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["restaurant_freq"] = out["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)

    # rain indicator: 1 for rain / heavy_rain, 0 for clear, NaN if weather unknown
    rain = out["weather"].map({"clear": 0.0, "rain": 1.0, "heavy_rain": 1.0})
    out["distance_x_rain"] = out["distance_km"] * rain
    out["distance_band"] = pd.cut(out["distance_km"], bins=DIST_BINS, labels=DIST_LABELS).astype(object)

    out[CATEGORICAL_FEATURES] = out[CATEGORICAL_FEATURES].astype(object)
    out = out[MODEL_FEATURES]
    out.index = df.index
    return out


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Imputation + scaling + one-hot encoding.

    linear=True  -> OneHotEncoder(drop="first"): avoids the dummy trap so the
                    linear design matrix (with intercept) has full column rank.
    linear=False -> keep every dummy (fine for trees).
    Unknown categories at prediction time are ignored (all-zero dummies).
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                           sparse_output=False)
    categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                            ("onehot", onehot)])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts: dict, linear: bool) -> Pipeline:
    """build_features -> preprocessing -> model, as one scikit-learn Pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_validation_split(train: pd.DataFrame):
    """THE ETA validation split, defined once and reused everywhere in Stage 1:
    80/20 random split of the training set, seed 42 (no stratification for a
    regression target). Returns (fit_part, val_part)."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
