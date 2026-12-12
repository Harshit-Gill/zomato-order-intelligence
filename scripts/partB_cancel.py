"""Part B, Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_cancel.py

Uses the Part A split and the Stage 1 design: build_features is the first
pipeline step (leak-free feature set), logistic regression uses drop="first"
one-hot encoding, tree models keep every dummy. No choice (model, threshold)
ever looks at the test set; test figures are reported only.

Sections: framing and imbalance (task 9), leakage audit (task 10), logistic
regression (task 11), resampling comparison in stratified CV (task 12).
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.features import SEED, build_features, compute_freq_counts, make_pipeline, make_preprocessor
from src.report_utils import md_table, write_auto_section

REPORT = "reports/partB_cancel_risk.md"
TARGET = "cancelled"
FN_COST, FP_COST = 120, 15  # INR: missed cancellation, unnecessary confirmation call
np.random.seed(SEED)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq_counts = compute_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # the same folds for every approach

# --------------------------------------------------------------------------
# Task 9: framing and imbalance diagnostics
# --------------------------------------------------------------------------
counts = pd.DataFrame({
    "set": ["train", "test"],
    "completed (0)": [int((y_train == 0).sum()), int((y_test == 0).sum())],
    "cancelled (1)": [int((y_train == 1).sum()), int((y_test == 1).sum())],
    "positive rate": [y_train.mean(), y_test.mean()],
})
dummy = DummyClassifier(strategy="constant", constant=0).fit(train, y_train)
dummy_acc = accuracy_score(y_test, dummy.predict(test))
no_skill_pr_auc = float(y_test.mean())
print(f"Class counts train {counts.iloc[0, 1]}/{counts.iloc[0, 2]}, test {counts.iloc[1, 1]}/{counts.iloc[1, 2]} | "
      f"'never cancelled' accuracy {dummy_acc:.4f} | no-skill PR-AUC {no_skill_pr_auc:.4f}")

# --------------------------------------------------------------------------
# Task 10: leakage audit. A deliberately leaky model, for evidence only.
# --------------------------------------------------------------------------
LEAKY = ["refund_issued", "delivery_time_min"]


def leaky_features(df, freq_counts):
    """build_features plus the two post-outcome columns (NEVER used after this demo)."""
    out = build_features(df, freq_counts)
    out[LEAKY] = df[LEAKY].to_numpy()
    return out


leaky_prep = ColumnTransformer([("base", make_preprocessor(linear=True), slice(0, -2)),
                                ("leak", StandardScaler(), slice(-2, None))])
leaky_pipe = Pipeline([("features", FunctionTransformer(leaky_features, kw_args={"freq_counts": freq_counts})),
                       ("prep", leaky_prep), ("model", LogisticRegression())])
leaky_pipe.fit(train, y_train)
leaky_auc = roc_auc_score(y_test, leaky_pipe.predict_proba(test)[:, 1])
refund_given_cancel = train.loc[train.cancelled == 1, "refund_issued"].mean()
print(f"Leaky logistic regression (with refund_issued, delivery_time_min) test ROC-AUC {leaky_auc:.4f} | "
      f"refund_issued = 1 for {100 * refund_given_cancel:.0f}% of cancelled training orders")

# --------------------------------------------------------------------------
# Task 11: logistic regression, default and class-weighted (leak-free features)
# --------------------------------------------------------------------------


def threshold_metrics(y, prob, thr=0.5):
    """Confusion-matrix cells and precision / recall / F1 / cost at a threshold."""
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "cost_per_1000": 1000 * (FN_COST * fn + FP_COST * fp) / len(y)}


lr_default = make_pipeline(LogisticRegression(), freq_counts, linear=True).fit(train, y_train)
prob_default = lr_default.predict_proba(test)[:, 1]
m_default = threshold_metrics(y_test, prob_default)

# Verify the library metrics by hand from the confusion-matrix cells.
tp, fp, fn = m_default["tp"], m_default["fp"], m_default["fn"]
hand_p = tp / (tp + fp) if tp + fp else 0.0
hand_r = tp / (tp + fn)
hand_f1 = 2 * hand_p * hand_r / (hand_p + hand_r) if hand_p + hand_r else 0.0
assert abs(hand_p - m_default["precision"]) < 1e-12
assert abs(hand_r - m_default["recall"]) < 1e-12
assert abs(hand_f1 - m_default["f1"]) < 1e-12
print(f"LR default @0.5: TP {tp} FP {fp} FN {fn} | precision {hand_p:.4f} recall {hand_r:.4f} F1 {hand_f1:.4f} "
      f"(hand-computed == sklearn: OK)")

five = test.head(5)
five_tbl = pd.DataFrame({"order_id": five["order_id"], "actual": five[TARGET],
                         "predict() class": lr_default.predict(five),
                         "predict_proba() P(cancel)": lr_default.predict_proba(five)[:, 1]})

lr_weighted = make_pipeline(LogisticRegression(class_weight="balanced"), freq_counts, linear=True).fit(train, y_train)
prob_weighted = lr_weighted.predict_proba(test)[:, 1]
m_weighted = threshold_metrics(y_test, prob_weighted)
print(f"LR class-weighted @0.5: TP {m_weighted['tp']} FP {m_weighted['fp']} FN {m_weighted['fn']} | precision "
      f"{m_weighted['precision']:.4f} recall {m_weighted['recall']:.4f} F1 {m_weighted['f1']:.4f}")

# --------------------------------------------------------------------------
# Task 12: five approaches, stratified 5-fold CV, identical folds
# --------------------------------------------------------------------------
neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
smote_pipe = ImbPipeline([  # imblearn pipeline: SMOTE runs on the training folds only
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(linear=True)),
    ("smote", SMOTE(random_state=SEED)),
    ("model", LogisticRegression()),
])
approaches = {
    "(a) logistic regression, default": make_pipeline(LogisticRegression(), freq_counts, linear=True),
    "(b) logistic regression, class weights": make_pipeline(LogisticRegression(class_weight="balanced"),
                                                            freq_counts, linear=True),
    "(c) logistic regression + SMOTE (train folds only)": smote_pipe,
    "(d) random forest, class weights": make_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                               random_state=SEED, n_jobs=-1), freq_counts, linear=False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(
        XGBClassifier(scale_pos_weight=neg_pos_ratio, n_estimators=300, max_depth=3, learning_rate=0.05,
                      random_state=SEED, n_jobs=-1, eval_metric="logloss"), freq_counts, linear=False),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, pipe in approaches.items():
    cv = cross_validate(pipe, train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
    cv_rows.append({"approach": name, **{m: float(cv[f"test_{m}"].mean()) for m in scoring},
                    "pr_auc_fold_std": float(cv["test_pr_auc"].std())})
    print(f"  {name:<52} PR-AUC {cv['test_pr_auc'].mean():.4f} +/- {cv['test_pr_auc'].std():.4f} | "
          f"ROC-AUC {cv['test_roc_auc'].mean():.4f} | recall {cv['test_recall'].mean():.3f}")
cv_df = pd.DataFrame(cv_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best, second = cv_df.iloc[0], cv_df.iloc[1]
near_tie = (best.pr_auc - second.pr_auc) < best.pr_auc_fold_std
print(f"Best approach by mean CV PR-AUC: {best.approach} ({best.pr_auc:.4f}); runner-up {second.approach} "
      f"({second.pr_auc:.4f}); gap {best.pr_auc - second.pr_auc:.4f} vs fold std {best.pr_auc_fold_std:.4f} -> "
      f"{'NEAR-TIE' if near_tie else 'clear winner'}")

# --------------------------------------------------------------------------
# Generated report sections
# --------------------------------------------------------------------------
write_auto_section(REPORT, "framing", "\n\n".join([
    md_table(counts),
    f"- Accuracy of a 'never cancelled' dummy classifier on the test set: **{dummy_acc:.4f}**.",
    f"- Precision-recall AUC of a no-skill classifier = the test positive rate = **{no_skill_pr_auc:.4f}**.",
]))
write_auto_section(REPORT, "leakage", "\n".join([
    f"- Logistic regression trained **with** `refund_issued` and `delivery_time_min`: test ROC-AUC **{leaky_auc:.4f}**.",
    f"- In the training set, `refund_issued` is 1 for **{100 * refund_given_cancel:.1f}%** of cancelled orders "
    f"(the generator sets it to 1 for every cancellation).",
]))
cm_tbl = lambda m: (f"| | predicted 0 | predicted 1 |\n|---|---|---|\n| actual 0 | {m['tn']} (TN) | {m['fp']} (FP) |\n"
                    f"| actual 1 | {m['fn']} (FN) | {m['tp']} (TP) |")
write_auto_section(REPORT, "logistic", "\n\n".join([
    "**Default logistic regression, threshold 0.5 (test set)**", cm_tbl(m_default),
    f"Precision {m_default['precision']:.4f}, recall {m_default['recall']:.4f}, F1 {m_default['f1']:.4f}. "
    f"Hand check from the cells: precision = TP/(TP+FP) = {hand_p:.4f}, recall = TP/(TP+FN) = {hand_r:.4f}, "
    f"F1 = 2PR/(P+R) = {hand_f1:.4f}; all three asserted equal to scikit-learn within 1e-12.",
    "**Class prediction vs predicted probability for five test orders**",
    md_table(five_tbl),
    "**Logistic regression with class_weight='balanced', threshold 0.5 (test set)**", cm_tbl(m_weighted),
    f"Precision {m_weighted['precision']:.4f}, recall {m_weighted['recall']:.4f}, F1 {m_weighted['f1']:.4f}.",
]))
write_auto_section(REPORT, "resampling", "\n\n".join([
    f"Stratified 5-fold CV on the training set (`StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds "
    f"for every approach). Metrics at the default 0.5 threshold except the two AUCs. "
    f"XGBoost `scale_pos_weight` = negatives / positives = {neg_pos_ratio:.3f}.",
    md_table(cv_df),
    f"**Chosen approach (highest mean CV PR-AUC): {best.approach}** ({best.pr_auc:.4f}). Runner-up: {second.approach} "
    f"({second.pr_auc:.4f}). Gap {best.pr_auc - second.pr_auc:.4f} vs fold standard deviation "
    f"{best.pr_auc_fold_std:.4f}: " + ("**a near-tie**; the stated criterion still picks the first."
                                       if near_tie else "the winner is clear."),
    "SMOTE pipeline structure (imblearn, so the sampler only runs inside `fit` on the training folds):",
    "```\n" + " -> ".join(f"{n}: {type(s).__name__}" for n, s in smote_pipe.steps) + "\n```",
]))
print(f"Report tables written to {REPORT}")

# ==========================================================================
# Task 13: interpretable decision tree, unpruned vs pruned
# ==========================================================================
from sklearn.model_selection import GridSearchCV, cross_val_predict  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text  # noqa: E402


def pr_auc_train_test(pipe):
    return (average_precision_score(y_train, pipe.predict_proba(train)[:, 1]),
            average_precision_score(y_test, pipe.predict_proba(test)[:, 1]))


tree_full = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts,
                          linear=False).fit(train, y_train)
full_tr, full_te = pr_auc_train_test(tree_full)
full_depth = tree_full.named_steps["model"].get_depth()

# Pruning settings are chosen by stratified CV PR-AUC on the TRAINING set (depth capped at 4
# so the printed rules stay readable).
prune_search = GridSearchCV(
    make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts, linear=False),
    {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [20, 50, 100, 200]},
    cv=skf, scoring="average_precision", n_jobs=-1).fit(train, y_train)
tree_pruned = prune_search.best_estimator_
pruned_tr, pruned_te = pr_auc_train_test(tree_pruned)
print(f"Decision tree unpruned (depth {full_depth}): PR-AUC train {full_tr:.4f}, test {full_te:.4f}, gap "
      f"{full_tr - full_te:.4f} | pruned {prune_search.best_params_}: train {pruned_tr:.4f}, test {pruned_te:.4f}, "
      f"gap {pruned_tr - pruned_te:.4f}")

# Root-node Gini impurity by hand: 1 - sum of squared class proportions in the training labels.
p1 = y_train.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(tree_pruned.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9, "root Gini mismatch"
print(f"Root Gini by hand {gini_hand:.12f} == library {gini_lib:.12f} (difference {abs(gini_hand - gini_lib):.1e})")
tree_names = list(tree_pruned.named_steps["prep"].get_feature_names_out())
tree_rules = export_text(tree_pruned.named_steps["model"], feature_names=tree_names, max_depth=4, decimals=3,
                         show_weights=True)

# ==========================================================================
# Task 14: threshold tuning by business cost, on OUT-OF-FOLD training probabilities
# ==========================================================================
CHOSEN_NAME = best.approach                      # chosen in task 12 by mean CV PR-AUC
chosen_pipe = approaches[CHOSEN_NAME]
oof_prob = cross_val_predict(chosen_pipe, train, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame([{"threshold": t, **threshold_metrics(y_train, oof_prob, t)} for t in thresholds])
best_row = sweep.loc[sweep["cost_per_1000"].idxmin()]   # first (lowest) threshold on ties
THRESHOLD = float(best_row["threshold"])
print(f"Cost sweep on training OOF probabilities ({len(thresholds)} thresholds 0.05..0.95): best threshold "
      f"{THRESHOLD:.2f}, OOF cost INR {best_row['cost_per_1000']:.1f} per 1,000 orders")

final_cancel = clone(chosen_pipe).fit(train, y_train)   # refit on the whole training set
prob_test = final_cancel.predict_proba(test)[:, 1]
test_at_thr = threshold_metrics(y_test, prob_test, THRESHOLD)
test_at_05 = threshold_metrics(y_test, prob_test, 0.5)
test_pr_auc = float(average_precision_score(y_test, prob_test))
test_roc_auc = float(roc_auc_score(y_test, prob_test))
print(f"Test @ {THRESHOLD:.2f}: cost INR {test_at_thr['cost_per_1000']:.1f}/1000, recall {test_at_thr['recall']:.3f}, "
      f"precision {test_at_thr['precision']:.3f} | test @ 0.50: cost INR {test_at_05['cost_per_1000']:.1f}/1000, "
      f"recall {test_at_05['recall']:.3f} | test PR-AUC {test_pr_auc:.4f}")

import json  # noqa: E402
import os  # noqa: E402

os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": THRESHOLD, "model": CHOSEN_NAME, "chosen_on": "training out-of-fold probabilities, "
               "stratified 5-fold, seed 42", "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST,
               "oof_cost_per_1000_inr": round(float(best_row["cost_per_1000"]), 2)}, f, indent=2)

# ==========================================================================
# Task 15: SHAP explanation of the tree-based candidate (XGBoost, approach e)
# ==========================================================================
import shap  # noqa: E402

xgb_pipe = clone(approaches["(e) XGBoost, scale_pos_weight"]).fit(train, y_train)
xgb_model = xgb_pipe.named_steps["model"]
X_test_tree = xgb_pipe[:-1].transform(test)
xgb_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_tree)
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(X_test_tree, output_margin=True)
global_imp = (pd.Series(np.abs(shap_values).mean(axis=0), index=xgb_names)
              .sort_values(ascending=False).head(5).rename("mean_abs_shap").reset_index()
              .rename(columns={"index": "feature"}))
xgb_prob = xgb_model.predict_proba(X_test_tree)[:, 1]
order_idx = {"highest risk": int(np.argmax(xgb_prob)),
             "near the median": int(np.argsort(xgb_prob)[len(xgb_prob) // 2]),
             "lowest risk": int(np.argmin(xgb_prob))}
local_rows = []
for label, i in order_idx.items():
    total = base_value + shap_values[i].sum()
    assert abs(total - margin[i]) < 1e-4, f"SHAP additivity failed for {label}"
    top = np.argsort(-np.abs(shap_values[i]))[:3]
    local_rows.append({"order": label, "order_id": int(test.iloc[i]["order_id"]), "P(cancel)": float(xgb_prob[i]),
                       "base value (log-odds)": base_value,
                       **{f"top{k + 1}": f"{xgb_names[j]} ({shap_values[i][j]:+.3f})" for k, j in enumerate(top)},
                       "base + sum(SHAP)": float(total), "raw margin": float(margin[i])})
    print(f"SHAP {label}: order {int(test.iloc[i]['order_id'])}, base {base_value:.4f} + sum {shap_values[i].sum():.4f}"
          f" = {total:.6f} vs margin {margin[i]:.6f} (OK)")
local_df = pd.DataFrame(local_rows)
order_details = test.iloc[list(order_idx.values())][["order_id", "distance_km", "rider_load", "weather",
                                                     "payment_mode", "order_value_inr", "promo_used", "cancelled"]]

# ==========================================================================
# Task 16: save the final cancel-risk pipeline (build_features is its first step)
# ==========================================================================
import joblib  # noqa: E402

joblib.dump(final_cancel, "models/cancel_pipeline.joblib", compress=3)
size_kb = os.path.getsize("models/cancel_pipeline.joblib") / 1e3
assert size_kb < 25_000
print(f"Saved models/cancel_pipeline.joblib ({size_kb:.1f} KB, first step "
      f"{final_cancel.steps[0][1].func.__name__}) and models/cancel_threshold.json (threshold {THRESHOLD:.2f})")

# ---------------------------- report sections ----------------------------
write_auto_section(REPORT, "tree", "\n\n".join([
    "| tree | settings | train PR-AUC | test PR-AUC | train - test gap |\n|---|---|---|---|---|\n"
    f"| unpruned | Gini, no depth limit (grew to depth {full_depth}) | {full_tr:.4f} | {full_te:.4f} | {full_tr - full_te:.4f} |\n"
    f"| pruned | {prune_search.best_params_} (chosen by stratified 5-fold CV PR-AUC on train) | {pruned_tr:.4f} | "
    f"{pruned_te:.4f} | {pruned_tr - pruned_te:.4f} |",
    f"Root-node Gini by hand: 1 - (p0^2 + p1^2) with p1 = {p1:.6f} gives **{gini_hand:.12f}**; library "
    f"`tree_.impurity[0]` = **{gini_lib:.12f}**; asserted equal within 1e-9.",
    "**Pruned tree rules** (`export_text`, depth at most 4; weights are [completed, cancelled] training counts)",
    "```\n" + tree_rules.strip() + "\n```",
]))
write_auto_section(REPORT, "threshold", "\n\n".join([
    f"Chosen model from task 12: **{CHOSEN_NAME}**. Out-of-fold probabilities come from `cross_val_predict` with the "
    f"same stratified 5-fold split on the training set. Cost per 1,000 orders = 1000 x (120 x FN + 15 x FP) / n.",
    f"**Selected threshold: {THRESHOLD:.2f}** (lowest OOF cost, INR {best_row['cost_per_1000']:.1f} per 1,000 "
    f"orders). Saved to `models/cancel_threshold.json`.",
    "**Test set at the chosen threshold vs at 0.5** (the threshold was fixed before looking at the test set)",
    md_table(pd.DataFrame([{"threshold": THRESHOLD, **test_at_thr}, {"threshold": 0.5, **test_at_05}]), floatfmt="{:.4f}"),
    f"Test PR-AUC of the refitted model: {test_pr_auc:.4f}; ROC-AUC {test_roc_auc:.4f}. For reference, flagging no "
    f"order costs INR {1000 * FN_COST * y_test.sum() / len(y_test):.1f} per 1,000 test orders and flagging every order "
    f"costs INR {1000 * FP_COST * (y_test == 0).sum() / len(y_test):.1f}.",
    "<details><summary>Full cost sweep on training out-of-fold probabilities (0.05 to 0.95, step 0.01)</summary>\n\n"
    + md_table(sweep, floatfmt="{:.4f}") + "\n\n</details>",
]))
write_auto_section(REPORT, "shap", "\n\n".join([
    "XGBoost (approach e) refitted on the whole training set; `shap.TreeExplainer` on the 2,392 preprocessed test rows.",
    "**Global importance: top five features by mean |SHAP| (log-odds units)**",
    md_table(global_imp),
    "**Three test orders** (contributions in log-odds; + pushes towards cancellation)",
    md_table(local_df),
    "Raw inputs of those orders:", md_table(order_details.reset_index(drop=True)),
    "Additivity `base value + sum(SHAP) == predict(X, output_margin=True)` asserted within 1e-4 for all three orders.",
]))
write_auto_section(REPORT, "artefact", "\n".join([
    f"- `models/cancel_pipeline.joblib` ({size_kb:.1f} KB): {CHOSEN_NAME}, refitted on all training rows; steps "
    + " -> ".join(f"`{n}`" for n, _ in final_cancel.steps) + "; the first step is "
    "`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.",
    f"- `models/cancel_threshold.json`: threshold {THRESHOLD:.2f}.",
    "- As with every pickle, load it only from a trusted source.",
]))
print(f"Report tables written to {REPORT}")
