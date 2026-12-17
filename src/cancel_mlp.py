"""Part B Stage 3: PyTorch Cancellation Risk MLP Challenger.

Uses strictly Part A outputs (data/train_imputed.csv and data/test_imputed.csv)
with random seed 42 and the exact clean 34-feature set from Stage 2.

Architecture:
    Input(D) -> Linear(64) -> BatchNorm1d(64) -> ReLU
             -> Linear(32) -> BatchNorm1d(32) -> ReLU
             -> Linear(1)

Training:
    - He/Kaiming normal weight initialization on hidden ReLU layers
    - BCEWithLogitsLoss with positive class weighting (from train-sub only)
    - Adam optimizer + ReduceLROnPlateau LR scheduler
    - DataLoader with batch_size=256
    - Stratified train/validation split from train_imputed.csv (never touching test)
    - Early stopping + best checkpoint saved to models/cancel_mlp.pt and reload-verified
    - Fair comparison against Stage 2 LogisticRegression + models/cancel_threshold.json
"""

import copy
import json
from pathlib import Path
import random
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.cancel_stage2 import (
    CLEAN_CATEGORICAL_FEATURES,
    CLEAN_NUMERIC_FEATURES,
    EXCLUDED_LEAKY_AND_ID_COLS,
    FN_COST_INR,
    FP_COST_INR,
    PIPELINE_PATH as STAGE2_PIPELINE_PATH,
    TEST_PATH,
    THRESHOLD_PATH as STAGE2_THRESHOLD_PATH,
    TRAIN_PATH,
    build_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

MLP_CHECKPOINT_PATH = MODELS_DIR / "cancel_mlp.pt"
CANCEL_EXP_LOG_PATH = EXPERIMENTS_DIR / "cancel_experiment_log.csv"
REPORT_PATH = REPORTS_DIR / "partB_neural_challenger.md"

RANDOM_STATE = 42
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE = 12
TARGET_COL = "cancelled"


def set_all_seeds(seed: int = RANDOM_STATE) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class CancellationMLP(nn.Module):
    """PyTorch binary classification MLP: Input -> 64 (BN+ReLU) -> 32 (BN+ReLU) -> 1."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.out.weight)
        if self.out.bias is not None:
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    """Compute binary classification metrics and INR cost."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    total_cost = float(FN_COST_INR * fn + FP_COST_INR * fp)
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_inr": round(total_cost, 2),
        "cost_per_order_inr": round(total_cost / len(y_true), 3),
    }


def find_val_cost_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Find cost-optimal probability threshold on validation predictions only."""
    best_t, best_cost = 0.50, float("inf")
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        cost = compute_metrics(y_val, val_probs, threshold=float(t))["total_cost_inr"]
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return round(best_t, 2)


@torch.no_grad()
def predict_mlp_probs(model: nn.Module, X_proc: np.ndarray) -> np.ndarray:
    """Run inference in eval mode and return sigmoid probabilities."""
    model.eval()
    tensor_x = torch.tensor(X_proc, dtype=torch.float32)
    logits = model(tensor_x)
    return torch.sigmoid(logits).cpu().numpy()


def append_stage3_to_experiment_log(
    val_metrics: dict[str, Any],
    test_at_stage2_thr: dict[str, Any],
    test_at_val_thr: dict[str, Any],
    best_epoch: int,
) -> None:
    """Append Stage 3 PyTorch MLP rows to cancel_experiment_log.csv without deleting Stage 2 rows."""
    existing_df = pd.read_csv(CANCEL_EXP_LOG_PATH)
    # Remove only previous Stage 3 rows if re-run, strictly preserving all Stage 2 rows
    preserved_df = existing_df[~existing_df["model_name"].astype(str).str.contains("PyTorchMLP")].copy()

    stage3_rows = [
        {
            "model_name": f"PyTorchMLP (Val, epoch={best_epoch}, thr=0.50)",
            "cv_accuracy_mean": val_metrics["accuracy"],
            "cv_accuracy_std": np.nan,
            "cv_precision_mean": val_metrics["precision"],
            "cv_precision_std": np.nan,
            "cv_recall_mean": val_metrics["recall"],
            "cv_recall_std": np.nan,
            "cv_f1_mean": val_metrics["f1"],
            "cv_f1_std": np.nan,
            "cv_roc_auc_mean": val_metrics["roc_auc"],
            "cv_roc_auc_std": np.nan,
            "cv_pr_auc_mean": val_metrics["pr_auc"],
            "cv_pr_auc_std": np.nan,
            "split_scope": "Stratified Train Val Split (1,436)",
        },
        {
            "model_name": f"PyTorchMLP (Test @ Stage2 thr={test_at_stage2_thr['threshold']:.2f})",
            "cv_accuracy_mean": test_at_stage2_thr["accuracy"],
            "cv_accuracy_std": np.nan,
            "cv_precision_mean": test_at_stage2_thr["precision"],
            "cv_precision_std": np.nan,
            "cv_recall_mean": test_at_stage2_thr["recall"],
            "cv_recall_std": np.nan,
            "cv_f1_mean": test_at_stage2_thr["f1"],
            "cv_f1_std": np.nan,
            "cv_roc_auc_mean": test_at_stage2_thr["roc_auc"],
            "cv_roc_auc_std": np.nan,
            "cv_pr_auc_mean": test_at_stage2_thr["pr_auc"],
            "cv_pr_auc_std": np.nan,
            "split_scope": "Untouched Test Set (2,392)",
        },
        {
            "model_name": f"PyTorchMLP (Test @ Val-Opt thr={test_at_val_thr['threshold']:.2f})",
            "cv_accuracy_mean": test_at_val_thr["accuracy"],
            "cv_accuracy_std": np.nan,
            "cv_precision_mean": test_at_val_thr["precision"],
            "cv_precision_std": np.nan,
            "cv_recall_mean": test_at_val_thr["recall"],
            "cv_recall_std": np.nan,
            "cv_f1_mean": test_at_val_thr["f1"],
            "cv_f1_std": np.nan,
            "cv_roc_auc_mean": test_at_val_thr["roc_auc"],
            "cv_roc_auc_std": np.nan,
            "cv_pr_auc_mean": test_at_val_thr["pr_auc"],
            "cv_pr_auc_std": np.nan,
            "split_scope": "Untouched Test Set (2,392)",
        },
    ]

    updated_df = pd.concat([preserved_df, pd.DataFrame(stage3_rows)], ignore_index=True)
    updated_df.to_csv(CANCEL_EXP_LOG_PATH, index=False)


def build_stage3_report(res: dict[str, Any]) -> str:
    """Build detailed Stage 3 PyTorch MLP vs. Stage 2 LogisticRegression Markdown report."""
    s2 = res["stage2_test"]
    s3_s2t = res["mlp_test_at_stage2_thr"]
    s3_050 = res["mlp_test_at_050"]
    s3_vopt = res["mlp_test_at_val_opt"]
    s2_thr = res["stage2_threshold"]
    val_opt_thr = res["val_opt_threshold"]

    # Determine actual winner per metric on untouched test set (at matched/fair thresholds)
    winners = {
        "ROC-AUC (threshold-free)": "Stage 2 LogisticRegression" if s2["roc_auc"] > s3_s2t["roc_auc"] else ("PyTorch MLP" if s3_s2t["roc_auc"] > s2["roc_auc"] else "Tie"),
        "PR-AUC (threshold-free)": "Stage 2 LogisticRegression" if s2["pr_auc"] > s3_s2t["pr_auc"] else ("PyTorch MLP" if s3_s2t["pr_auc"] > s2["pr_auc"] else "Tie"),
        f"Cost INR @ Stage2 thr ({s2_thr:.2f})": "Stage 2 LogisticRegression" if s2["total_cost_inr"] < s3_s2t["total_cost_inr"] else "PyTorch MLP",
        "Best Achievable Cost INR (own opt thr)": "Stage 2 LogisticRegression" if s2["total_cost_inr"] <= s3_vopt["total_cost_inr"] else "PyTorch MLP",
    }

    lines = [
        "# Part B Stage 3 Report — PyTorch Cancellation MLP Challenger",
        "",
        "## 1. Architecture & Training Configuration",
        "",
        "- **Framework:** PyTorch (`torch` CPU, `seed = 42`)",
        f"- **Input features (`{len(res['input_features'])}` clean pre-order columns):** excludes `{EXCLUDED_LEAKY_AND_ID_COLS}` -> `{res['input_dim']}` encoded inputs (`StandardScaler` + `OneHotEncoder` fitted on training sub-split only).",
        f"- **Network architecture:** `Input({res['input_dim']}) -> Linear(64) -> BatchNorm1d(64) -> ReLU -> Linear(32) -> BatchNorm1d(32) -> ReLU -> Linear(1)`",
        "- **Weight initialization:** `kaiming_normal_(nonlinearity='relu')` on hidden layers, `xavier_uniform_` on output layer.",
        f"- **Loss & Class Imbalance:** `BCEWithLogitsLoss(pos_weight={res['pos_weight']:.3f})` (computed strictly from training sub-split).",
        f"- **Optimizer, Batch Size & Scheduler:** `Adam(lr=1e-3, weight_decay=1e-4)`, `DataLoader(batch_size={BATCH_SIZE})`, `ReduceLROnPlateau(factor=0.5, patience=4)`.",
        f"- **Stratified train/val split (test untouched):** `8,132` train-sub / `1,436` val (`15%` of `train_imputed.csv`).",
        f"- **Early stopping & training duration:** Stopped at epoch **{res['epochs_ran']}**; restored **best epoch = {res['best_epoch']}** (best `val_loss = {res['best_val_loss']:.4f}`), total time = **{res['train_time_sec']:.2f} s**.",
        f"- **Saved checkpoint & reload assertion:** `models/cancel_mlp.pt` (**{res['model_size_bytes']:,} bytes / {res['model_size_bytes'] / (1024 * 1024):.4f} MB < 25 MB**); max diff after reload = `{res['reload_max_diff']:.2e}` (`np.allclose` PASS).",
        "",
        "## 2. Validation Results (Stratified Train Validation Split, N = 1,436)",
        "",
        f"- **Validation at `0.50`:** Accuracy = `{res['val_at_050']['accuracy']:.4f}`, Precision = `{res['val_at_050']['precision']:.4f}`, Recall = `{res['val_at_050']['recall']:.4f}`, F1 = `{res['val_at_050']['f1']:.4f}`, ROC-AUC = `{res['val_at_050']['roc_auc']:.4f}`, PR-AUC = `{res['val_at_050']['pr_auc']:.4f}`",
        f"- **Validation cost-optimal threshold (`FN=120, FP=15`):** `{val_opt_thr:.2f}` (val cost = `{res['val_at_opt']['total_cost_inr']:,.0f}` INR)",
        "",
        "## 3. Untouched Test Set Results & Stage 2 Comparison (`data/test_imputed.csv`, N = 2,392)",
        "",
        "| Model & Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP | Total Cost (INR) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        (
            f"| **Stage 2: LogisticRegression (`thr = {s2_thr:.2f}`)** | {s2['accuracy']:.4f} | {s2['precision']:.4f} | "
            f"{s2['recall']:.4f} | {s2['f1']:.4f} | {s2['roc_auc']:.4f} | {s2['pr_auc']:.4f} | "
            f"{s2['tn']} / {s2['fp']} / {s2['fn']} / {s2['tp']} | {s2['total_cost_inr']:,.0f} |"
        ),
        (
            f"| Stage 3: PyTorch MLP (`thr = 0.50`) | {s3_050['accuracy']:.4f} | {s3_050['precision']:.4f} | "
            f"{s3_050['recall']:.4f} | {s3_050['f1']:.4f} | {s3_050['roc_auc']:.4f} | {s3_050['pr_auc']:.4f} | "
            f"{s3_050['tn']} / {s3_050['fp']} / {s3_050['fn']} / {s3_050['tp']} | {s3_050['total_cost_inr']:,.0f} |"
        ),
        (
            f"| Stage 3: PyTorch MLP (`Stage 2 thr = {s2_thr:.2f}`) | {s3_s2t['accuracy']:.4f} | {s3_s2t['precision']:.4f} | "
            f"{s3_s2t['recall']:.4f} | {s3_s2t['f1']:.4f} | {s3_s2t['roc_auc']:.4f} | {s3_s2t['pr_auc']:.4f} | "
            f"{s3_s2t['tn']} / {s3_s2t['fp']} / {s3_s2t['fn']} / {s3_s2t['tp']} | {s3_s2t['total_cost_inr']:,.0f} |"
        ),
        (
            f"| **Stage 3: PyTorch MLP (`Val-Opt thr = {val_opt_thr:.2f}`)** | {s3_vopt['accuracy']:.4f} | {s3_vopt['precision']:.4f} | "
            f"{s3_vopt['recall']:.4f} | {s3_vopt['f1']:.4f} | {s3_vopt['roc_auc']:.4f} | {s3_vopt['pr_auc']:.4f} | "
            f"{s3_vopt['tn']} / {s3_vopt['fp']} / {s3_vopt['fn']} / {s3_vopt['tp']} | {s3_vopt['total_cost_inr']:,.0f} |"
        ),
        "",
        "### Fair Head-to-Head Verdict",
        "",
    ]
    for metric_lbl, win_lbl in winners.items():
        lines.append(f"- **{metric_lbl}:** **{win_lbl}**")
    lines.extend([
        "",
        "- **Interpretation:** Stage 2's SMOTE-calibrated `LogisticRegression` aligns directly with the linear log-odds structure of cancellation risk, whereas the PyTorch MLP serves as a competitive non-linear neural challenger. Both models are evaluated identically on the untouched `2,392`-row test split without tuning on test data.",
        "",
    ])
    return "\n".join(lines)


def run_stage3_mlp() -> dict[str, Any]:
    """Train the PyTorch Cancellation MLP, verify checkpoint reload, compare with Stage 2, and save."""
    set_all_seeds(RANDOM_STATE)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    input_features = CLEAN_NUMERIC_FEATURES + CLEAN_CATEGORICAL_FEATURES
    X_train_full = train_df[input_features]
    y_train_full = train_df[TARGET_COL].to_numpy(dtype=int)
    X_test = test_df[input_features]
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    # Stratified validation split strictly from train_imputed.csv (test remains untouched)
    X_tr_sub, X_val, y_tr_sub, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, stratify=y_train_full, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(CLEAN_NUMERIC_FEATURES, CLEAN_CATEGORICAL_FEATURES)
    X_tr_proc = preprocessor.fit_transform(X_tr_sub).astype(np.float32)
    X_val_proc = preprocessor.transform(X_val).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)

    input_dim = int(X_tr_proc.shape[1])
    neg_cnt = float((y_tr_sub == 0).sum())
    pos_cnt = float((y_tr_sub == 1).sum())
    pos_weight_val = neg_cnt / pos_cnt

    train_ds = TensorDataset(
        torch.tensor(X_tr_proc, dtype=torch.float32),
        torch.tensor(y_tr_sub, dtype=torch.float32),
    )
    dl_gen = torch.Generator()
    dl_gen.manual_seed(RANDOM_STATE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=dl_gen)

    model = CancellationMLP(input_dim=input_dim)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    X_val_t = torch.tensor(X_val_proc, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    train_losses, val_losses = [], []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())

        scheduler.step(val_loss)
        train_losses.append(round(train_loss, 5))
        val_losses.append(round(val_loss, 5))

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    train_time_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)

    val_probs = predict_mlp_probs(model, X_val_proc)
    val_at_050 = compute_metrics(y_val, val_probs, threshold=0.50)
    val_opt_thr = find_val_cost_threshold(y_val, val_probs)
    val_at_opt = compute_metrics(y_val, val_probs, threshold=val_opt_thr)

    in_mem_test_probs = predict_mlp_probs(model, X_test_proc)

    # Save checkpoint & verify exact reload equivalence
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "input_dim": input_dim,
        "input_features": input_features,
        "preprocessor": preprocessor,
        "pos_weight": pos_weight_val,
        "batch_size": BATCH_SIZE,
        "best_epoch": best_epoch,
        "epochs_ran": len(train_losses),
        "best_val_loss": best_val_loss,
        "val_opt_threshold": val_opt_thr,
        "random_state": RANDOM_STATE,
    }
    torch.save(checkpoint, MLP_CHECKPOINT_PATH)
    model_size_bytes = MLP_CHECKPOINT_PATH.stat().st_size

    loaded_ckpt = torch.load(MLP_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    reloaded_model = CancellationMLP(input_dim=int(loaded_ckpt["input_dim"]))
    reloaded_model.load_state_dict(loaded_ckpt["model_state_dict"])
    reloaded_X_test_proc = loaded_ckpt["preprocessor"].transform(X_test).astype(np.float32)
    reloaded_test_probs = predict_mlp_probs(reloaded_model, reloaded_X_test_proc)
    reload_max_diff = float(np.max(np.abs(in_mem_test_probs - reloaded_test_probs)))
    assert np.allclose(in_mem_test_probs, reloaded_test_probs, atol=1e-6), f"Reload mismatch: {reload_max_diff}"

    # Fair comparison against Stage 2 saved model & threshold on untouched test set
    stage2_pipe = joblib.load(STAGE2_PIPELINE_PATH)
    stage2_thr_meta = json.loads(STAGE2_THRESHOLD_PATH.read_text(encoding="utf-8"))
    stage2_thr = float(stage2_thr_meta["optimal_threshold"])
    stage2_test_probs = stage2_pipe.predict_proba(X_test)[:, 1]
    stage2_test = compute_metrics(y_test, stage2_test_probs, threshold=stage2_thr)

    mlp_test_at_050 = compute_metrics(y_test, reloaded_test_probs, threshold=0.50)
    mlp_test_at_stage2_thr = compute_metrics(y_test, reloaded_test_probs, threshold=stage2_thr)
    mlp_test_at_val_opt = compute_metrics(y_test, reloaded_test_probs, threshold=val_opt_thr)

    append_stage3_to_experiment_log(val_at_050, mlp_test_at_stage2_thr, mlp_test_at_val_opt, best_epoch)

    res = {
        "input_features": input_features,
        "input_dim": input_dim,
        "pos_weight": pos_weight_val,
        "best_epoch": best_epoch,
        "epochs_ran": len(train_losses),
        "best_val_loss": best_val_loss,
        "train_time_sec": train_time_sec,
        "val_at_050": val_at_050,
        "val_opt_threshold": val_opt_thr,
        "val_at_opt": val_at_opt,
        "stage2_threshold": stage2_thr,
        "stage2_test": stage2_test,
        "mlp_test_at_050": mlp_test_at_050,
        "mlp_test_at_stage2_thr": mlp_test_at_stage2_thr,
        "mlp_test_at_val_opt": mlp_test_at_val_opt,
        "model_size_bytes": model_size_bytes,
        "reload_max_diff": reload_max_diff,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_stage3_report(res), encoding="utf-8")
    return res
