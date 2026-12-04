"""Deterministic evaluation pipeline. Writes model/metrics.json.

Primary protocol (the one behind the reported 97.72% / 99.40 numbers, on Linux):
StratifiedKFold(5, shuffle=True, random_state=10), XGBoost params below,
scale_pos_weight computed once on the full dataset. Everything else in the
output (per-fold scale_pos_weight, repeated CV, nested CV, baseline) is
reported alongside it as a sensitivity check.
"""
import json
import os
import platform
import sys
import warnings

import numpy as np
import sklearn
import xgboost
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURES, load_xy

SEED = 10
N_SPLITS = 5
REPEAT_SEEDS = list(range(10, 20))
METRICS_PATH = os.path.join("model", "metrics.json")
METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc",
               "specificity", "brier"]


def class_weight(y):
    """negatives / positives, the legacy scale_pos_weight."""
    y = np.asarray(y)
    return float(np.sum(y == 0) / np.sum(y == 1))


def make_params(y_for_weight):
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": class_weight(y_for_weight),
        "tree_method": "hist",
        "random_state": 10,
        "n_estimators": 746,
        "learning_rate": 0.061201,
        "max_depth": 4,
        "subsample": 0.664585,
        "colsample_bytree": 0.805884,
        "min_child_weight": 2,
        "gamma": 0.000084,
        "reg_alpha": 0.115272,
        "reg_lambda": 0.002050,
    }


def fold_metrics(y_true, proba, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "specificity": float(tn / (tn + fp)),
        "brier": float(brier_score_loss(y_true, proba)),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def summarize(folds):
    mean = {k: float(np.mean([f[k] for f in folds])) for k in METRIC_KEYS}
    std = {k: float(np.std([f[k] for f in folds])) for k in METRIC_KEYS}
    return mean, std


def run_cv(X, y, seed=SEED, per_fold_weight=False, keep_models=False):
    """Run the 5-fold protocol. Returns folds, oof proba/pred, models, splits."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    global_weight = class_weight(y)
    oof_proba = np.zeros(len(y))
    oof_pred = np.zeros(len(y), dtype=int)
    folds, models, splits = [], [], []
    for k, (tr, va) in enumerate(skf.split(X, y)):
        params = make_params(y)
        params["scale_pos_weight"] = (
            class_weight(y.iloc[tr]) if per_fold_weight else global_weight)
        model = XGBClassifier(**params)
        model.fit(X.iloc[tr], y.iloc[tr],
                  eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
        proba = model.predict_proba(X.iloc[va])[:, 1]
        pred = model.predict(X.iloc[va])
        oof_proba[va], oof_pred[va] = proba, pred
        m = fold_metrics(y.iloc[va], proba, pred)
        m["fold"] = k
        folds.append(m)
        splits.append((tr, va))
        if keep_models:
            models.append(model)
    return folds, oof_proba, oof_pred, models, splits


def pooled(y, proba, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def cv_block(X, y, per_fold_weight=False, keep_models=False):
    folds, proba, pred, models, splits = run_cv(
        X, y, per_fold_weight=per_fold_weight, keep_models=keep_models)
    mean, std = summarize(folds)
    block = {"n_splits": N_SPLITS, "folds": folds, "mean": mean, "std": std,
             "pooled_oof": pooled(y, proba, pred)}
    return block, proba, models, splits


def repeated_cv(X, y):
    accs, aucs = [], []
    for seed in REPEAT_SEEDS:
        folds, *_ = run_cv(X, y, seed=seed)
        accs.append(np.mean([f["accuracy"] for f in folds]))
        aucs.append(np.mean([f["roc_auc"] for f in folds]))
    return {
        "n_repeats": len(REPEAT_SEEDS), "seeds": REPEAT_SEEDS,
        "note": "mean over 5 folds per seed; the split seed varies, XGBoost "
                "random_state stays 10",
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "roc_auc_mean": float(np.mean(aucs)),
        "roc_auc_std": float(np.std(aucs)),
        "accuracy_min": float(np.min(accs)),
        "accuracy_max": float(np.max(accs)),
    }


def baseline_logistic(X, y, splits):
    """Previous demo model: standardized logistic regression on the 10 means."""
    cols = [c for c in FEATURES if c.endswith("_mean")]
    accs, aucs = [], []
    for tr, va in splits:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=1000, random_state=42))
        clf.fit(X.iloc[tr][cols], y.iloc[tr])
        proba = clf.predict_proba(X.iloc[va][cols])[:, 1]
        accs.append(accuracy_score(y.iloc[va], clf.predict(X.iloc[va][cols])))
        aucs.append(roc_auc_score(y.iloc[va], proba))
    return {
        "accuracy": float(np.mean(accs)), "roc_auc": float(np.mean(aucs)),
        "note": "previous demo model (standardized logistic regression on the "
                "10 _mean features), same 5 folds, mean of per-fold metrics",
    }


def curves(y, proba):
    fpr, tpr, _ = roc_curve(y, proba)
    prec, rec, _ = precision_recall_curve(y, proba)
    order = np.argsort(proba, kind="mergesort")
    bins = np.array_split(order, 10)
    yy = np.asarray(y)
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                "auc": float(roc_auc_score(y, proba))},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist(),
               "ap": float(average_precision_score(y, proba))},
        "calibration": {
            "bin_mean_pred": [float(np.mean(proba[b])) for b in bins],
            "bin_frac_pos": [float(np.mean(yy[b])) for b in bins],
            "bin_count": [int(len(b)) for b in bins],
            "brier": float(brier_score_loss(y, proba)),
            "method": "raw OOF probabilities, 10 quantile bins",
        },
    }


def fit_final(X, y):
    """Booster refit on all rows with the primary-protocol params."""
    model = XGBClassifier(**make_params(y))
    model.fit(X, y, verbose=False)
    return model


def gain_importance(model):
    score = model.get_booster().get_score(importance_type="gain")
    items = [{"feature": f, "value": float(score.get(f, 0.0))}
             for f in FEATURES]
    return sorted(items, key=lambda d: (-d["value"], d["feature"]))


def shap_importance(model, X):
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    vals = np.abs(sv).mean(axis=0)
    items = [{"feature": f, "value": float(v)} for f, v in zip(FEATURES, vals)]
    return sorted(items, key=lambda d: (-d["value"], d["feature"]))


def perm_importance(X, y, models, splits, n_repeats=10):
    """Permutation importance on each held-out fold, metric = ROC-AUC drop."""
    per_fold = []
    for model, (_, va) in zip(models, splits):
        r = permutation_importance(
            model, X.iloc[va], y.iloc[va], scoring="roc_auc",
            n_repeats=n_repeats, random_state=SEED)
        per_fold.append(r.importances)  # (n_features, n_repeats)
    allr = np.concatenate(per_fold, axis=1)
    items = [{"feature": f, "mean": float(allr[i].mean()),
              "std": float(allr[i].std())} for i, f in enumerate(FEATURES)]
    return {"metric": "ROC-AUC decrease on held-out fold, 10 repeats x 5 folds",
            "values": sorted(items, key=lambda d: (-d["mean"], d["feature"]))}


def build_metrics():
    X, y, _ = load_xy()
    primary, oof, models, splits = cv_block(X, y, keep_models=True)
    sens, *_ = cv_block(X, y, per_fold_weight=True)
    final = fit_final(X, y)
    perm = perm_importance(X, y, models, splits)
    out = {
        "meta": {
            "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
            "python": platform.python_version(), "seed": SEED,
            "n_samples": int(len(y)), "n_features": len(FEATURES),
            "params": make_params(y),
        },
        "cv": primary,
        "cv_per_fold_scale_pos_weight": {
            "note": "sensitivity: scale_pos_weight computed on each training "
                    "fold instead of the full dataset (the primary protocol "
                    "uses the full dataset; the leak is only the class ratio)",
            **sens},
        "repeated_cv": repeated_cv(X, y),
    }
    out.update(curves(y, oof))
    out["importance"] = {
        "gain": gain_importance(final),
        "gain_note": "XGBoost gain, booster refit on all 569 rows",
        "permutation": perm["values"],
        "permutation_note": perm["metric"] + " (fold models)",
        "shap_mean_abs": shap_importance(final, X),
        "shap_note": "mean |SHAP| (log-odds) of the refit booster over all rows",
    }
    out["baseline"] = {
        "logistic_regression_cv": baseline_logistic(X, y, splits),
        "note": "previous demo model, same folds"}
    from nested_cv import nested_cv
    out["nested_cv"] = nested_cv(X, y, splits)
    return out


def write_metrics(path=METRICS_PATH):
    metrics = build_metrics()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=1, allow_nan=False)
        f.write("\n")
    return metrics


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    m = write_metrics()
    print(f"wrote {METRICS_PATH}")
    print("mean accuracy %.6f  mean roc_auc %.6f" %
          (m["cv"]["mean"]["accuracy"], m["cv"]["mean"]["roc_auc"]))
    print("per-fold scale_pos_weight: accuracy %.6f  roc_auc %.6f" %
          (m["cv_per_fold_scale_pos_weight"]["mean"]["accuracy"],
           m["cv_per_fold_scale_pos_weight"]["mean"]["roc_auc"]))
    print("nested CV:", m["nested_cv"]["mean"], m["nested_cv"]["std"])
    sys.exit(0)
