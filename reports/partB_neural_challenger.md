# Part B, Stage 3: Neural-network challenger (PyTorch)

> **Note to author (delete before submission):** tables between the
> `BEGIN AUTO` / `END AUTO` markers are written by `scripts/partB_neural.py`.
> The prose outside them is a draft: rewrite it in your own words.

Reproduce with `PYTHONPATH=. python scripts/partB_neural.py` (after
`scripts/partB_cancel.py`, whose fitted preprocessing it reuses).

## 1. Data and preprocessing

The network uses the same `data/train.csv` and `data/test.csv`, and the
**same fitted preprocessing as Stage 2**: the `features` (build_features) and
`prep` (impute, scale, one-hot with drop="first") steps of
`models/cancel_pipeline.joblib`, converted to dense float32 arrays. 20 percent
of the training set (stratified on `cancelled`, seed 42) is held out as the
validation set for early stopping, the learning-rate scheduler and the
network's threshold. The test set is touched only for the final comparison.

## 2. Architecture, loss and optimiser

<!-- BEGIN AUTO:architecture -->
```
CancelMLP(
  (net): Sequential(
    (0): Linear(in_features=31, out_features=64, bias=True)
    (1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
    (2): ReLU()
    (3): Linear(in_features=64, out_features=32, bias=True)
    (4): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
    (5): ReLU()
    (6): Linear(in_features=32, out_features=1, bias=True)
  )
)
```

| count | value |
|---|---|
| by formula: (31 x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) + 2 x 64 + 2 x 32 | 4353 |
| `sum(p.numel() for p in model.parameters())` | 4353 |

Asserted equal. Linear layers use `nn.init.kaiming_normal_(..., nonlinearity='relu')` with zero biases.

Loss: `BCEWithLogitsLoss(pos_weight=14.277)` (negatives / positives in the network's training part). Optimiser: Adam, lr 1e-3. Scheduler: ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3). Mini-batches of 256, shuffled; early stopping patience 8, cap 60 epochs.
<!-- END AUTO:architecture -->

Batch normalisation comes **before** each ReLU on both hidden layers, and the
output layer is a plain linear unit that produces a logit. The training loop
follows the five steps in order: `optimizer.zero_grad()`, forward pass, loss,
`loss.backward()`, `optimizer.step()`. Evaluation calls `model.eval()` inside
`torch.no_grad()`, so batch normalisation uses its running statistics and no
gradients are tracked.

## 3. Training log (one row per epoch)

<!-- BEGIN AUTO:epochs -->
| epoch | train_loss | val_pr_auc | lr | note |
|---|---|---|---|---|
| 1 | 1.44148 | 0.15566 | 0.00100 | best so far (saved) |
| 2 | 1.19209 | 0.21515 | 0.00100 | best so far (saved) |
| 3 | 1.10930 | 0.23308 | 0.00100 | best so far (saved) |
| 4 | 1.06655 | 0.25510 | 0.00100 | best so far (saved) |
| 5 | 1.03104 | 0.26492 | 0.00100 | best so far (saved) |
| 6 | 1.00794 | 0.28192 | 0.00100 | best so far (saved) |
| 7 | 0.98335 | 0.27640 | 0.00100 | no improvement (1/8) |
| 8 | 0.96385 | 0.27404 | 0.00100 | no improvement (2/8) |
| 9 | 0.94332 | 0.27678 | 0.00100 | no improvement (3/8) |
| 10 | 0.93244 | 0.27123 | 0.00100 | no improvement (4/8) |
| 11 | 0.92142 | 0.27771 | 0.00050 | no improvement (5/8) |
| 12 | 0.90617 | 0.27405 | 0.00050 | no improvement (6/8) |
| 13 | 0.89916 | 0.27448 | 0.00050 | no improvement (7/8) |
| 14 | 0.89255 | 0.27630 | 0.00050 | no improvement (8/8) -> early stop |

Early stopping triggered after epoch **14**; best validation PR-AUC **0.2819** at epoch **6**, saved with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`. Reloaded into a freshly constructed `CancelMLP`: maximum absolute difference of validation logits = 0.0e+00 (asserted < 1e-6).
<!-- END AUTO:epochs -->

**Reading (draft):** the validation PR-AUC peaks early, and the `lr` column
shows the scheduler halving the learning rate each time the metric stalls for
3 epochs. After 8 epochs without improvement, early stopping ends training and
the best checkpoint is restored. This small network overfits quickly on about
500 positive examples.

## 4. Comparison with the Stage 2 model (test set)

Both thresholds follow the Stage 2 cost rule (120 x FN + 15 x FP), and neither
was chosen on the test set.

<!-- BEGIN AUTO:comparison -->
| model | threshold | threshold chosen on | test PR-AUC | recall | precision | cost INR / 1,000 orders |
|---|---|---|---|---|---|---|
| Stage 2 logistic regression | 0.1200 | cost sweep on training out-of-fold probabilities | 0.3347 | 0.5414 | 0.2450 | 5255.0167 |
| Stage 3 neural network | 0.5900 | cost sweep on the 20% validation probabilities | 0.2871 | 0.5924 | 0.1902 | 5693.9799 |
<!-- END AUTO:comparison -->

## 5. Recommendation (draft, at most 150 words; rewrite in your own words)

Serve the **Stage 2 logistic regression**. On the same test orders it has the
higher precision-recall AUC (0.33 vs 0.29) and the lower business cost
(about INR 5,255 vs 5,694 per 1,000 orders), while the network's only edge is
slightly higher recall bought with many more false alarms. The logistic model is
also far easier to trust and explain: each coefficient says how a factor (COD,
distance, rider load) moves the odds, which operations staff and auditors can
check, while the network is a black box that would need SHAP-style tooling
for every decision. Finally, it is cheaper to run and maintain: a 3.5 KB
scikit-learn pipeline with no PyTorch dependency at serving time, and
deterministic retraining in seconds. The network does not earn its place yet.
It could be revisited with more data or richer features.
