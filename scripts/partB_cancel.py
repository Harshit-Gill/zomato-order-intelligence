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
