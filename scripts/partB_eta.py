"""Part B, Stage 1: delivery-time (ETA) regression.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_eta.py

Protocol (no choice ever looks at the test set):
  * 5-fold cross-validation on the training set (KFold, shuffle, seed 42) -> cv_rmse
  * ONE ETA validation split (80/20 of train, seed 42) -> val_rmse, RF OOB
    comparison, XGBoost early stopping
  * the model with the lowest mean CV RMSE is chosen, refitted on the whole
    training set, and evaluated ONCE on data/test.csv (the FINAL log row)

Writes experiments/experiment_log.csv, models/eta_pipeline.joblib and the
generated tables inside reports/partB_eta_model.md.
"""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (CATEGORICAL_FEATURES, DIST_BINS, DIST_LABELS, SEED, compute_freq_counts,
                          eta_validation_split, make_pipeline)
from src.report_utils import md_table, write_auto_section

REPORT = "reports/partB_eta_model.md"
LOG_PATH = "experiments/experiment_log.csv"
MODEL_PATH = "models/eta_pipeline.joblib"
TARGET = "delivery_time_min"
np.random.seed(SEED)


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Data, the frequency counts, the CV folds and the ETA validation split
# --------------------------------------------------------------------------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq_counts = compute_freq_counts(train)          # training orders only
data_version = sha256_file("data/train.csv")      # same value in every log row
kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
fit_part, val_part = eta_validation_split(train)  # defined once, reused below
print(f"train {len(train)} | ETA fit part {len(fit_part)} | ETA validation part {len(val_part)} | test {len(test)}")

# --------------------------------------------------------------------------
# Task 1: baseline = training mean (test RMSE is a reporting figure only)
# --------------------------------------------------------------------------
baseline = DummyRegressor(strategy="mean").fit(train, y_train)
baseline_test_rmse = rmse(y_test, baseline.predict(test))
target_rmse = 0.7 * baseline_test_rmse
print(f"Baseline (train mean {y_train.mean():.3f}) test RMSE {baseline_test_rmse:.3f} -> 30% target: RMSE <= {target_rmse:.3f}")

# --------------------------------------------------------------------------
# Task 2: full-rank check of the linear-family design matrix (drop="first")
# --------------------------------------------------------------------------
lin_prep = make_pipeline(LinearRegression(), freq_counts, linear=True)[:-1].fit(train)
X_lin = np.asarray(lin_prep.transform(train))
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
lin_names = list(lin_prep.named_steps["prep"].get_feature_names_out())
assert rank == X_lin.shape[1] + 1, "linear design matrix is rank-deficient"
print(f"Linear design matrix rank {rank} = columns + intercept {X_lin.shape[1] + 1}")

# --------------------------------------------------------------------------
# Experiment-log helper: CV on the full training set + fit on the 80% part
# --------------------------------------------------------------------------
runs = []


def log_run(run_id, model_name, pipe, params, notes=""):
    """5-fold CV RMSE on train, then val RMSE from a fit on the ETA fit part."""
    cv = cross_validate(pipe, train, y_train, cv=kfold, scoring="neg_root_mean_squared_error", n_jobs=-1)
    cv_rmse = -cv["test_score"]
    val_pipe = clone(pipe).fit(fit_part, fit_part[TARGET])
    val_rmse = rmse(val_part[TARGET], val_pipe.predict(val_part))
    runs.append({"run_id": run_id, "model": model_name, "data_version": data_version,
                 "params_json": json.dumps(params, sort_keys=True, default=str),
                 "cv_rmse_mean": round(float(cv_rmse.mean()), 4), "cv_rmse_std": round(float(cv_rmse.std()), 4),
                 "val_rmse": round(val_rmse, 4), "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes,
                 "_pipe": pipe})
    print(f"  {run_id:<4} {model_name:<28} cv_rmse {cv_rmse.mean():.3f} +/- {cv_rmse.std():.3f} | val_rmse {val_rmse:.3f}")
    return val_pipe


print("Experiment runs:")
log_run("R01", "baseline_mean", make_pipeline(DummyRegressor(), freq_counts, linear=True), {"strategy": "mean"},
        "predicts the training mean")

# --------------------------------------------------------------------------
# Task 3: linear regression and kNN (k chosen by 5-fold CV)
# --------------------------------------------------------------------------
lr_pipe = make_pipeline(LinearRegression(), freq_counts, linear=True)
log_run("R02", "linear_regression", lr_pipe, {}, "OLS, drop=first one-hot")
lr_full = clone(lr_pipe).fit(train, y_train)
coefs = pd.DataFrame({"feature": lin_names, "coef_min": lr_full.named_steps["model"].coef_})
coefs["abs"] = coefs.coef_min.abs()
top_coefs = coefs.sort_values("abs", ascending=False).head(3)
lin_cats = lr_full.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
baseline_cats = {f: c[0] for f, c in zip(CATEGORICAL_FEATURES, lin_cats.categories_)}

knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor(), freq_counts, linear=True),
                        {"model__n_neighbors": list(range(3, 32, 2))}, cv=kfold,
                        scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y_train)
knn_table = pd.DataFrame({"k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
                          "mean_cv_rmse": -knn_grid.cv_results_["mean_test_score"],
                          "std_cv_rmse": knn_grid.cv_results_["std_test_score"]})
best_k = int(knn_grid.best_params_["model__n_neighbors"])
print(f"kNN exhaustive grid: best k = {best_k}")
log_run("R03", "knn_untuned", make_pipeline(KNeighborsRegressor(n_neighbors=5), freq_counts, linear=True),
        {"n_neighbors": 5}, "sklearn default k")
log_run("R04", "knn_gridsearch_best", make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq_counts, linear=True),
        {"n_neighbors": best_k}, "k from exhaustive grid 3..31 odd")

# --------------------------------------------------------------------------
# Task 4: Ridge, Lasso, ElasticNet over a log grid of 10 alphas
# --------------------------------------------------------------------------
alphas = np.logspace(-3, 2, 10)
reg_results, reg_best = [], {}
for name, est, grid in [
    ("ridge", Ridge(), {"model__alpha": alphas}),
    ("lasso", Lasso(max_iter=50000), {"model__alpha": alphas}),
    ("elasticnet", ElasticNet(max_iter=50000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]}),
]:
    gs = GridSearchCV(make_pipeline(est, freq_counts, linear=True), grid, cv=kfold,
                      scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y_train)
    reg_best[name] = gs
    for params, score in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"]):
        reg_results.append({"model": name, "alpha": params["model__alpha"],
                            "l1_ratio": params.get("model__l1_ratio", ""), "mean_cv_rmse": -score})
    print(f"{name}: best {gs.best_params_} cv_rmse {-gs.best_score_:.4f}")

for rid, name in [("R05", "ridge"), ("R06", "lasso"), ("R07", "elasticnet")]:
    best_params = {k.replace("model__", ""): float(v) for k, v in reg_best[name].best_params_.items()}
    log_run(rid, f"{name}_gridsearch_best", clone(reg_best[name].best_estimator_), best_params,
            "penalty chosen by exhaustive 5-fold grid")

lasso_model = reg_best["lasso"].best_estimator_.named_steps["model"]
lasso_zero = [n for n, c in zip(lin_names, lasso_model.coef_) if c == 0.0]
enet_model = reg_best["elasticnet"].best_estimator_.named_steps["model"]
enet_zero = [n for n, c in zip(lin_names, enet_model.coef_) if c == 0.0]
ridge_zero = int((reg_best["ridge"].best_estimator_.named_steps["model"].coef_ == 0).sum())
print(f"Lasso zeroed {len(lasso_zero)} coefficients: {lasso_zero} | Ridge zeroed {ridge_zero}")

# --------------------------------------------------------------------------
# Task 5: random forest (OOB vs validation) and XGBoost with early stopping
# --------------------------------------------------------------------------
rf_params = {"n_estimators": 200, "min_samples_leaf": 10, "max_features": 1.0}
rf_pipe = make_pipeline(RandomForestRegressor(**rf_params, oob_score=True, random_state=SEED, n_jobs=-1),
                        freq_counts, linear=False)
rf_val_pipe = log_run("R08", "random_forest_leaf10", rf_pipe, rf_params, "200 trees, min_samples_leaf=10")
rf_model = rf_val_pipe.named_steps["model"]
rf_oob_r2 = float(rf_model.oob_score_)
rf_val_r2 = float(r2_score(val_part[TARGET], rf_val_pipe.predict(val_part)))
rf_test_r2 = float(r2_score(y_test, rf_val_pipe.predict(test)))  # reporting figure only
print(f"Random forest R2: OOB {rf_oob_r2:.4f} | ETA validation {rf_val_r2:.4f} | test (reporting) {rf_test_r2:.4f}")
log_run("R09", "random_forest_leaf3_sqrt",
        make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features="sqrt",
                                            random_state=SEED, n_jobs=-1), freq_counts, linear=False),
        {"n_estimators": 200, "min_samples_leaf": 3, "max_features": "sqrt"}, "decorrelated trees variant")

# Importances of the RF fitted on the 80% part: impurity vs permutation (on the validation part)
tree_names = list(rf_val_pipe.named_steps["prep"].get_feature_names_out())
X_val_tree = rf_val_pipe[:-1].transform(val_part)
imp_impurity = pd.Series(rf_model.feature_importances_, index=tree_names).sort_values(ascending=False)
perm = permutation_importance(rf_model, X_val_tree, val_part[TARGET], n_repeats=10, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False)

# XGBoost early stopping on the ETA validation split (NOT inside any CV)
tree_prep = make_pipeline(None, freq_counts, linear=False)[:-1].fit(fit_part)
xgb_es = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=100, random_state=SEED, n_jobs=-1)
xgb_es.fit(tree_prep.transform(fit_part), fit_part[TARGET],
           eval_set=[(tree_prep.transform(val_part), val_part[TARGET])], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"XGBoost early stopping: best iteration {best_iter} (val RMSE {xgb_es.best_score:.4f})")
xgb_es_params = {"n_estimators": best_iter + 1, "learning_rate": 0.03, "max_depth": 4,
                 "subsample": 0.8, "colsample_bytree": 0.8}
log_run("R10", "xgboost_early_stop_rounds",
        make_pipeline(XGBRegressor(**xgb_es_params, random_state=SEED, n_jobs=-1), freq_counts, linear=False),
        xgb_es_params, "n_estimators fixed to the early-stopping best iteration + 1 (no early stopping inside CV)")
log_run("R11", "xgboost_default", make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1), freq_counts, linear=False),
        {}, "library defaults")

# --------------------------------------------------------------------------
# Task 6: randomised search (20 configurations) for XGBoost
# --------------------------------------------------------------------------
xgb_space = {"model__n_estimators": [200, 400, 600, 800], "model__max_depth": [2, 3, 4, 5, 6],
             "model__learning_rate": [0.02, 0.05, 0.1], "model__subsample": [0.7, 0.85, 1.0],
             "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [1, 5, 10],
             "model__reg_lambda": [0.1, 1.0, 10.0]}
xgb_rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), freq_counts, linear=False),
                            xgb_space, n_iter=20, cv=kfold, scoring="neg_root_mean_squared_error",
                            random_state=SEED, n_jobs=-1).fit(train, y_train)
xgb_rs_params = {k.replace("model__", ""): v for k, v in xgb_rs.best_params_.items()}
print(f"XGBoost randomised search (20 configs): best {xgb_rs_params} cv_rmse {-xgb_rs.best_score_:.4f}")
log_run("R12", "xgboost_randomsearch_best", clone(xgb_rs.best_estimator_), xgb_rs_params,
        "best of 20 random configurations")
rs_table = (pd.DataFrame(xgb_rs.cv_results_["params"])
            .rename(columns=lambda c: c.replace("model__", ""))
            .assign(mean_cv_rmse=-xgb_rs.cv_results_["mean_test_score"])
            .sort_values("mean_cv_rmse").reset_index(drop=True))

# --------------------------------------------------------------------------
# Choose by lowest mean CV RMSE, refit on all training data, test ONCE
# --------------------------------------------------------------------------
chosen = min(runs, key=lambda r: r["cv_rmse_mean"])
final_pipe = clone(chosen["_pipe"]).fit(train, y_train)
pred_test = final_pipe.predict(test)
test_rmse, test_mae, test_r2 = rmse(y_test, pred_test), float(mean_absolute_error(y_test, pred_test)), float(r2_score(y_test, pred_test))
reduction = 1 - test_rmse / baseline_test_rmse
runs.append({**{k: v for k, v in chosen.items() if k != "_pipe"}, "run_id": "FINAL",
             "test_rmse": round(test_rmse, 4), "test_mae": round(test_mae, 4), "test_r2": round(test_r2, 4),
             "notes": f"chosen = {chosen['run_id']} (lowest cv_rmse_mean); refit on full train; val_rmse from the 80% fit"})
log_df = pd.DataFrame([{k: v for k, v in r.items() if k != "_pipe"} for r in runs])
os.makedirs("experiments", exist_ok=True)
log_df.to_csv(LOG_PATH, index=False)
print(f"Chosen model: {chosen['run_id']} {chosen['model']} | FINAL test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, "
      f"R2 {test_r2:.4f} | reduction vs baseline {100 * reduction:.1f}% (target 30%) -> "
      f"{'MET' if reduction >= 0.30 else 'NOT MET'}")

# --------------------------------------------------------------------------
# Task 7: residuals and segments on the test set
# --------------------------------------------------------------------------
resid = y_test - pred_test
seg = test[["city", "distance_km"]].copy()
seg["resid"] = resid
seg["band"] = pd.cut(seg["distance_km"], bins=DIST_BINS, labels=DIST_LABELS).astype(object)
seg.loc[seg["distance_km"].isna(), "band"] = "distance missing"


def seg_table(col, order):
    rows = []
    for g in order:
        r = seg.loc[seg[col] == g, "resid"]
        rows.append({col: g, "orders": len(r), "rmse": float(np.sqrt((r ** 2).mean())),
                     "residual_mean": float(r.mean()), "residual_std": float(r.std())})
    return pd.DataFrame(rows)


by_city = seg_table("city", sorted(seg["city"].unique()))
by_band = seg_table("band", DIST_LABELS + ["distance missing"])
print(f"Residuals: mean {resid.mean():.3f}, std {resid.std():.3f} | RMSE by band: "
      + ", ".join(f"{r.band} {r.rmse:.2f}" for r in by_band.itertuples()))

# --------------------------------------------------------------------------
# Task 8: save the artefact, hash it, reload it and predict five test rows
# --------------------------------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / 1e6  # megabytes
model_sha = sha256_file(MODEL_PATH)
assert size_mb < 25, "model file too large"
reloaded = joblib.load(MODEL_PATH)  # only ever load model files from a trusted source
five = reloaded.predict(test.head(5))
assert np.allclose(five, pred_test[:5]), "reloaded model predicts differently"
print(f"Saved {MODEL_PATH}: {size_mb * 1000:.1f} KB, sha256 {model_sha}; first step = "
      f"{reloaded.steps[0][1].func.__name__}; 5 test predictions {np.round(five, 2).tolist()}")

# --------------------------------------------------------------------------
# Generated report sections
# --------------------------------------------------------------------------
write_auto_section(REPORT, "baseline", "\n".join([
    f"- Training mean delivery time: **{y_train.mean():.3f} min**.",
    f"- Baseline test RMSE (predict the training mean for every order): **{baseline_test_rmse:.3f} min** (reporting figure).",
    f"- Success criterion: final test RMSE at most **{target_rmse:.3f} min** (30% below the baseline).",
]))
write_auto_section(REPORT, "rank", f"Linear-family design matrix: {X_lin.shape[0]} rows x {X_lin.shape[1]} columns; "
                   f"`np.linalg.matrix_rank` with an intercept column = **{rank}**, columns + 1 = **{X_lin.shape[1] + 1}** "
                   f"(full column rank).")
write_auto_section(REPORT, "linear_knn", "\n\n".join([
    "**Three largest linear-regression coefficients (full training set; numeric features standardised, "
    "so a numeric coefficient is minutes per one standard deviation)**",
    md_table(top_coefs[["feature", "coef_min"]], floatfmt="{:.3f}"),
    "Baseline (dropped) category of each one-hot variable: "
    + ", ".join(f"`{k}` = {v}" for k, v in baseline_cats.items()) + ".",
    f"Training standard deviation of distance_km (non-missing): {train['distance_km'].std():.3f} km.",
    "**kNN: mean 5-fold CV RMSE per k (training set)**",
    md_table(knn_table, floatfmt="{:.4f}"),
    f"Chosen k = **{best_k}**.",
]))
reg_df = pd.DataFrame(reg_results)
write_auto_section(REPORT, "regularisation", "\n\n".join([
    "**Mean 5-fold CV RMSE over the penalty grid (alpha = 10 values from 1e-3 to 1e2, log-spaced)**",
    md_table(reg_df[reg_df.model != "elasticnet"].pivot(index="alpha", columns="model", values="mean_cv_rmse").reset_index(),
             floatfmt="{:.4f}"),
    "ElasticNet (alpha x l1_ratio):",
    md_table(reg_df[reg_df.model == "elasticnet"].pivot(index="alpha", columns="l1_ratio", values="mean_cv_rmse")
             .rename(columns=lambda c: f"l1_ratio={c}").reset_index(), floatfmt="{:.4f}"),
    "Chosen penalties: " + "; ".join(f"{n}: {reg_best[n].best_params_} (CV RMSE {-reg_best[n].best_score_:.4f})"
                                     for n in reg_best) + ".",
    f"Lasso sets **{len(lasso_zero)}** of {len(lin_names)} coefficients exactly to zero: "
    + (", ".join(f"`{z}`" for z in lasso_zero) if lasso_zero else "none") + ".",
    f"ElasticNet sets {len(enet_zero)} to zero; Ridge sets {ridge_zero} to zero.",
]))
write_auto_section(REPORT, "trees", "\n\n".join([
    "| model | metric | value |\n|---|---|---|\n"
    f"| random forest (200 trees, min_samples_leaf=10, fit on 80% part) | out-of-bag R2 | {rf_oob_r2:.4f} |\n"
    f"| same forest | R2 on ETA validation split | {rf_val_r2:.4f} |\n"
    f"| same forest | R2 on test (reporting only) | {rf_test_r2:.4f} |\n"
    f"| XGBoost (lr 0.03, depth 4) | best iteration (early stopping on ETA validation split, patience 100) | {best_iter} |\n"
    f"| same XGBoost | validation RMSE at best iteration | {xgb_es.best_score:.4f} |",
    "**Top five random-forest features by impurity importance and by permutation importance (validation split)**",
    md_table(pd.DataFrame({"rank": range(1, 6),
                           "impurity_feature": imp_impurity.index[:5], "impurity": imp_impurity.values[:5],
                           "permutation_feature": imp_perm.index[:5], "perm_increase_rmse": imp_perm.values[:5]})),
]))
write_auto_section(REPORT, "tuning", "\n\n".join([
    "**Randomised search over XGBoost (20 sampled configurations, 5-fold CV), sorted by CV RMSE**",
    md_table(rs_table, floatfmt="{:.4f}"),
    "**Experiment log** (`experiments/experiment_log.csv`; `data_version` = SHA-256 of `data/train.csv` = "
    f"`{data_version}`)",
    md_table(log_df.drop(columns=["data_version", "params_json"]), floatfmt="{:.4f}"),
    f"**Result:** chosen model **{chosen['model']}** ({chosen['run_id']}). FINAL test RMSE **{test_rmse:.3f}** min, "
    f"MAE {test_mae:.3f} min, R2 {test_r2:.4f}. That is a **{100 * reduction:.1f}%** reduction from the baseline "
    f"RMSE {baseline_test_rmse:.3f}, so the 30% target is **{'met' if reduction >= 0.30 else 'not met'}**.",
]))
write_auto_section(REPORT, "residuals", "\n\n".join([
    f"Test residuals (actual minus predicted): mean **{resid.mean():.3f}** min, standard deviation **{resid.std():.3f}** min, "
    f"MAE {test_mae:.3f} min.",
    "**RMSE by city (test)**", md_table(by_city, floatfmt="{:.3f}"),
    f"**RMSE by distance band (test)**: short = (0, 3] km, medium = (3, 7] km, long = above 7 km; rows with a "
    f"missing distance_km are reported separately.",
    md_table(by_band, floatfmt="{:.3f}"),
]))
write_auto_section(REPORT, "artefact", "\n".join([
    f"- File: `{MODEL_PATH}` ({size_mb * 1000:.1f} KB, saved with `joblib.dump(..., compress=3)`).",
    f"- SHA-256: `{model_sha}`",
    f"- First pipeline step: `FunctionTransformer({reloaded.steps[0][1].func.__name__}, kw_args={{'freq_counts': ...}})` "
    f"holding counts for {len(freq_counts)} restaurants.",
    f"- Reloaded and used on the first five rows of `data/test.csv`: {np.round(five, 2).tolist()}.",
]))
print(f"Report tables written to {REPORT}")
