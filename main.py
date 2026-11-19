"""Prints the 5-fold CV report (legacy protocol). See evaluate.py."""
import warnings

import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score

from evaluate import cv_block
from features import load_xy

warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

X, y, _ = load_xy()
block, oof_proba, _, _ = cv_block(X, y)

oof_pred = (oof_proba >= 0.5).astype(int)
print("\n=== Out-of-Fold Classification Report ===")
print(classification_report(y, oof_pred, target_names=["B", "M"]))
print(f"Overall OOF ROC-AUC: {roc_auc_score(y, oof_proba):.4f}")

results = pd.DataFrame(block["folds"])[["accuracy", "roc_auc", "precision",
                                        "recall", "f1"]]
print("\n=== Mean Metrics Across Folds ===")
print(results.mean().rename({"roc_auc": "auc"}))
