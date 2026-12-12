"""Part B, Stage 3: PyTorch neural-network challenger to the Stage 2 cancel-risk model.

Run from the repository root (after scripts/partB_cancel.py):
    PYTHONPATH=. python scripts/partB_neural.py

* Same train/test files and the SAME fitted preprocessing as Stage 2: the
  `features` and `prep` steps of models/cancel_pipeline.joblib, output as
  dense float32 arrays.
* 20% of the training set (stratified, seed 42) is held out as the network's
  validation set: early stopping, the LR scheduler and the network's cost
  threshold all use it. The test set is used only for the final comparison.
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.report_utils import md_table, write_auto_section

SEED = 42
REPORT = "reports/partB_neural_challenger.md"
FN_COST, FP_COST = 120, 15
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

# --------------------------------------------------------------------------
# Data through the Stage 2 fitted preprocessing
# --------------------------------------------------------------------------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
stage2 = joblib.load("models/cancel_pipeline.joblib")   # trusted: produced by this repository
threshold_stage2 = json.load(open("models/cancel_threshold.json"))["threshold"]
preprocess = stage2[:-1]                                # build_features -> ColumnTransformer (already fitted)

fit_df, val_df = train_test_split(train, test_size=0.2, stratify=train["cancelled"], random_state=SEED)
to_x = lambda df: np.asarray(preprocess.transform(df), dtype=np.float32)
X_fit, X_val, X_test = to_x(fit_df), to_x(val_df), to_x(test)
y_fit = fit_df["cancelled"].to_numpy(np.float32)
y_val = val_df["cancelled"].to_numpy(np.float32)
y_test = test["cancelled"].to_numpy(np.float32)
n_features = X_fit.shape[1]
print(f"Network data: fit {X_fit.shape}, validation {X_val.shape}, test {X_test.shape}")


# --------------------------------------------------------------------------
# Task 17: the model
# --------------------------------------------------------------------------
class CancelMLP(nn.Module):
    """input -> [Linear 64 -> BatchNorm -> ReLU] -> [Linear 32 -> BatchNorm -> ReLU] -> Linear 1 (a logit).

    Batch normalisation sits BEFORE each ReLU; the output layer has neither.
    """

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):   # He (Kaiming) initialisation for ReLU networks
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)      # one logit per order


model = CancelMLP(n_features)
formula = (n_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32  # linear + BN scale/shift
counted = sum(p.numel() for p in model.parameters())
assert formula == counted, "parameter counts differ"
print(f"Parameters by formula ({n_features}x64+64 + 64x32+32 + 32x1+1 + 2x64 + 2x32) = {formula}; "
      f"by sum(p.numel()) = {counted}")

# --------------------------------------------------------------------------
# Task 18: weighted BCE-with-logits and Adam
# --------------------------------------------------------------------------
pos_weight = float((y_fit == 0).sum() / (y_fit == 1).sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# Task 20: halve the LR when validation PR-AUC has not improved for 3 epochs
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit)), batch_size=BATCH,
                    shuffle=True, generator=torch.Generator().manual_seed(SEED))


def predict_logits(net, X):
    """Evaluation: eval mode (BatchNorm uses running stats) and no gradient tracking."""
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(X)).numpy()


# --------------------------------------------------------------------------
# Task 19 + 20: training loop, scheduler and early stopping
# --------------------------------------------------------------------------
history, best_auc, best_epoch, wait = [], -1.0, 0, 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total, n_seen = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()          # 1. zero the gradients
        logits = model(xb)             # 2. forward pass
        loss = loss_fn(logits, yb)     # 3. loss
        loss.backward()                # 4. backward pass
        optimizer.step()               # 5. optimiser step
        total += loss.item() * len(yb)
        n_seen += len(yb)
    val_auc = float(average_precision_score(y_val, predict_logits(model, X_val)))
    lr_now = optimizer.param_groups[0]["lr"]
    scheduler.step(val_auc)
    improved = val_auc > best_auc
    if improved:
        best_auc, best_epoch, wait = val_auc, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
    history.append({"epoch": epoch, "train_loss": total / n_seen, "val_pr_auc": val_auc, "lr": lr_now,
                    "note": "best so far (saved)" if improved else f"no improvement ({wait}/{PATIENCE})"})
    if wait >= PATIENCE:
        history[-1]["note"] += " -> early stop"
        break
stopped_at = history[-1]["epoch"]
print(f"Training stopped after epoch {stopped_at}; best validation PR-AUC {best_auc:.4f} at epoch {best_epoch}; "
      f"final LR {optimizer.param_groups[0]['lr']:.2e}")

# Reload the best checkpoint into a NEW model and compare validation logits
reloaded = CancelMLP(n_features)
reloaded.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
model.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
diff = float(np.abs(predict_logits(reloaded, X_val) - predict_logits(model, X_val)).max())
assert diff < 1e-6, "checkpoint reload changed the logits"
print(f"Checkpoint reload: max |logit difference| on validation = {diff:.1e} (< 1e-6)")

# --------------------------------------------------------------------------
# Task 21: compare with the Stage 2 model on the test set
# --------------------------------------------------------------------------


def cost_metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "cost_per_1000": 1000 * (FN_COST * fn + FP_COST * fp) / len(y), "tp": tp, "fp": fp, "fn": fn}


sigmoid = lambda z: 1 / (1 + np.exp(-z))
# Network threshold: the same cost rule, applied to its VALIDATION probabilities (never the test set).
val_prob_nn = sigmoid(predict_logits(model, X_val))
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
val_costs = [cost_metrics(y_val, val_prob_nn, t)["cost_per_1000"] for t in grid]
threshold_nn = float(grid[int(np.argmin(val_costs))])

test_prob_nn = sigmoid(predict_logits(model, X_test))
test_prob_lr = stage2.predict_proba(test)[:, 1]
rows = []
for name, prob, thr, rule in [
    ("Stage 2 logistic regression", test_prob_lr, threshold_stage2, "cost sweep on training out-of-fold probabilities"),
    ("Stage 3 neural network", test_prob_nn, threshold_nn, "cost sweep on the 20% validation probabilities"),
]:
    m = cost_metrics(y_test, prob, thr)
    rows.append({"model": name, "threshold": thr, "threshold chosen on": rule,
                 "test PR-AUC": float(average_precision_score(y_test, prob)),
                 "recall": m["recall"], "precision": m["precision"], "cost INR / 1,000 orders": m["cost_per_1000"]})
    print(f"{name:<28} thr {thr:.2f} | PR-AUC {rows[-1]['test PR-AUC']:.4f} | recall {m['recall']:.3f} | "
          f"precision {m['precision']:.3f} | cost INR {m['cost_per_1000']:.1f}/1000")
comparison = pd.DataFrame(rows)

# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
write_auto_section(REPORT, "architecture", "\n\n".join([
    "```\n" + str(model) + "\n```",
    f"| count | value |\n|---|---|\n| by formula: ({n_features} x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) + 2 x 64 + "
    f"2 x 32 | {formula} |\n| `sum(p.numel() for p in model.parameters())` | {counted} |",
    "Asserted equal. Linear layers use `nn.init.kaiming_normal_(..., nonlinearity='relu')` with zero biases.",
    f"Loss: `BCEWithLogitsLoss(pos_weight={pos_weight:.3f})` (negatives / positives in the network's training part). "
    f"Optimiser: Adam, lr 1e-3. Scheduler: ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3). "
    f"Mini-batches of {BATCH}, shuffled; early stopping patience {PATIENCE}, cap {MAX_EPOCHS} epochs.",
]))
write_auto_section(REPORT, "epochs", "\n\n".join([
    md_table(pd.DataFrame(history), floatfmt="{:.5f}"),
    f"Early stopping triggered after epoch **{stopped_at}**; best validation PR-AUC **{best_auc:.4f}** at epoch "
    f"**{best_epoch}**, saved with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`. Reloaded into a freshly "
    f"constructed `CancelMLP`: maximum absolute difference of validation logits = {diff:.1e} (asserted < 1e-6).",
]))
write_auto_section(REPORT, "comparison", md_table(comparison))
print(f"Report tables written to {REPORT}")
