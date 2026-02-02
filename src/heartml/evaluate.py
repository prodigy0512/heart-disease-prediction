from dataclasses import dataclass
from typing import Dict, Any
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, precision_score, recall_score, confusion_matrix, brier_score_loss
)

def _safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return roc_auc_score(y_true, y_prob)

@dataclass
class EvalResult:
    metrics: Dict[str, float]
    confusion: Dict[str, int]

def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> EvalResult:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "roc_auc": _safe_auc(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan"),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "brier": brier_score_loss(y_true, y_prob),
    }
    confusion = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return EvalResult(metrics=metrics, confusion=confusion)

def subgroup_metrics(df_X: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    out = {}

    if "sex" in df_X.columns:
        for s in sorted(df_X["sex"].dropna().unique().tolist()):
            idx = (df_X["sex"] == s).values
            if idx.sum() >= 10 and len(np.unique(y_true[idx])) == 2:
                out[f"sex={s}"] = {
                    "roc_auc": roc_auc_score(y_true[idx], y_prob[idx]),
                    "pr_auc": average_precision_score(y_true[idx], y_prob[idx]),
                    "n": int(idx.sum())
                }

    if "age" in df_X.columns:
        bins = pd.cut(df_X["age"], bins=[0, 40, 55, 70, 120], include_lowest=True)
        for b in bins.unique():
            idx = (bins == b).values
            if idx.sum() >= 10 and len(np.unique(y_true[idx])) == 2:
                out[f"age_bin={str(b)}"] = {
                    "roc_auc": roc_auc_score(y_true[idx], y_prob[idx]),
                    "pr_auc": average_precision_score(y_true[idx], y_prob[idx]),
                    "n": int(idx.sum())
                }

    return out
