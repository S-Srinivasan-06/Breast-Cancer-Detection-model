"""Nested CV: bounds the optimism from hyperparameters that were tuned without
a visible tuning script. Outer loop = the same 5 folds as the primary
protocol; inner loop = randomized search over a fixed space on the outer
training part only. Reported as a disclosed sensitivity check, not as the
headline number."""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from evaluate import class_weight

N_ITER = 20
INNER_SPLITS = 3
SPACE = {
    "n_estimators": randint(100, 800),
    "learning_rate": loguniform(0.01, 0.3),
    "max_depth": randint(2, 7),
    "subsample": uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.5, 0.5),
    "min_child_weight": randint(1, 6),
    "gamma": loguniform(1e-5, 1.0),
    "reg_alpha": loguniform(1e-3, 10.0),
    "reg_lambda": loguniform(1e-3, 10.0),
}


def nested_cv(X, y, outer_splits):
    folds = []
    for k, (tr, va) in enumerate(outer_splits):
        base = XGBClassifier(
            objective="binary:logistic", tree_method="hist", random_state=10,
            scale_pos_weight=class_weight(y.iloc[tr]))
        search = RandomizedSearchCV(
            base, SPACE, n_iter=N_ITER, scoring="roc_auc", refit=True,
            cv=StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=10),
            random_state=10)
        search.fit(X.iloc[tr], y.iloc[tr])
        proba = search.predict_proba(X.iloc[va])[:, 1]
        pred = (proba >= 0.5).astype(int)
        folds.append({
            "fold": k, "n": int(len(va)),
            "accuracy": float(accuracy_score(y.iloc[va], pred)),
            "roc_auc": float(roc_auc_score(y.iloc[va], proba)),
            "best_inner_roc_auc": float(search.best_score_),
        })
    return {
        "note": "sensitivity check: inner 3-fold randomized search "
                "(%d candidates, scoring roc_auc) on each outer training "
                "set, scale_pos_weight per training fold; outer = the same "
                "5 folds as the primary protocol. It bounds tuning optimism "
                "but is not the headline." % N_ITER,
        "n_iter": N_ITER, "inner_splits": INNER_SPLITS, "folds": folds,
        "mean": {"accuracy": float(np.mean([f["accuracy"] for f in folds])),
                 "roc_auc": float(np.mean([f["roc_auc"] for f in folds]))},
        "std": {"accuracy": float(np.std([f["accuracy"] for f in folds])),
                "roc_auc": float(np.std([f["roc_auc"] for f in folds]))},
    }
