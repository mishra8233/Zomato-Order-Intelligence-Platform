# Part B Stage 3 Report — PyTorch Cancellation MLP Challenger

## 1. Architecture & Training Configuration

- **Framework:** PyTorch (`torch` CPU, `seed = 42`)
- **Input features (`34` clean pre-order columns):** excludes `['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'refund_issued', 'delivery_time_min', 'cancelled']` -> `55` encoded inputs (`StandardScaler` + `OneHotEncoder` fitted on training sub-split only).
- **Network architecture:** `Input(55) -> Linear(64) -> BatchNorm1d(64) -> ReLU -> Linear(32) -> BatchNorm1d(32) -> ReLU -> Linear(1)`
- **Weight initialization:** `kaiming_normal_(nonlinearity='relu')` on hidden layers, `xavier_uniform_` on output layer.
- **Loss & Class Imbalance:** `BCEWithLogitsLoss(pos_weight=14.286)` (computed strictly from training sub-split).
- **Optimizer, Batch Size & Scheduler:** `Adam(lr=1e-3, weight_decay=1e-4)`, `DataLoader(batch_size=256)`, `ReduceLROnPlateau(factor=0.5, patience=4)`.
- **Stratified train/val split (test untouched):** `8,132` train-sub / `1,436` val (`15%` of `train_imputed.csv`).
- **Early stopping & training duration:** Stopped at epoch **20**; restored **best epoch = 8** (best `val_loss = 1.0945`), total time = **2.22 s**.
- **Saved checkpoint & reload assertion:** `models/cancel_mlp.pt` (**36,725 bytes / 0.0350 MB < 25 MB**); max diff after reload = `0.00e+00` (`np.allclose` PASS).

## 2. Validation Results (Stratified Train Validation Split, N = 1,436)

- **Validation at `0.50`:** Accuracy = `0.7451`, Precision = `0.1495`, Recall = `0.6170`, F1 = `0.2407`, ROC-AUC = `0.7612`, PR-AUC = `0.2353`
- **Validation cost-optimal threshold (`FN=120, FP=15`):** `0.67` (val cost = `8,085` INR)

## 3. Untouched Test Set Results & Stage 2 Comparison (`data/test_imputed.csv`, N = 2,392)

| Model & Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP | Total Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Stage 2: LogisticRegression (`thr = 0.68`)** | 0.8591 | 0.2399 | 0.5287 | 0.3300 | 0.8238 | 0.2743 | 1972 / 263 / 74 / 83 | 12,825 |
| Stage 3: PyTorch MLP (`thr = 0.50`) | 0.7571 | 0.1738 | 0.7197 | 0.2800 | 0.8097 | 0.2375 | 1698 / 537 / 44 / 113 | 13,335 |
| Stage 3: PyTorch MLP (`Stage 2 thr = 0.68`) | 0.8696 | 0.2355 | 0.4395 | 0.3067 | 0.8097 | 0.2375 | 2011 / 224 / 88 / 69 | 13,920 |
| **Stage 3: PyTorch MLP (`Val-Opt thr = 0.67`)** | 0.8629 | 0.2251 | 0.4459 | 0.2991 | 0.8097 | 0.2375 | 1994 / 241 / 87 / 70 | 14,055 |

### Fair Head-to-Head Verdict

- **ROC-AUC (threshold-free):** **Stage 2 LogisticRegression**
- **PR-AUC (threshold-free):** **Stage 2 LogisticRegression**
- **Cost INR @ Stage2 thr (0.68):** **Stage 2 LogisticRegression**
- **Best Achievable Cost INR (own opt thr):** **Stage 2 LogisticRegression**

- **Interpretation:** Stage 2's SMOTE-calibrated `LogisticRegression` aligns directly with the linear log-odds structure of cancellation risk, whereas the PyTorch MLP serves as a competitive non-linear neural challenger. Both models are evaluated identically on the untouched `2,392`-row test split without tuning on test data.
