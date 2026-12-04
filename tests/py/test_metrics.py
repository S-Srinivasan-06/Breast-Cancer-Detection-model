import json
import math

import numpy as np
import pytest

from evaluate import METRICS_PATH, cv_block
from features import load_xy

TOP_KEYS = {"meta", "cv", "cv_per_fold_scale_pos_weight", "repeated_cv", "roc",
            "pr", "calibration", "importance", "baseline", "nested_cv"}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc",
           "specificity", "brier"]


@pytest.fixture(scope="module")
def metrics():
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipeline():
    X, y, _ = load_xy()
    block, proba, _, _ = cv_block(X, y)
    return block, proba


def test_schema_keys(metrics):
    assert TOP_KEYS <= set(metrics)
    assert metrics["meta"]["seed"] == 10
    assert metrics["meta"]["n_samples"] == 569
    assert metrics["meta"]["n_features"] == 35
    cv = metrics["cv"]
    assert cv["n_splits"] == 5
    assert set(METRICS) <= set(cv["mean"]) and set(METRICS) <= set(cv["std"])
    assert {"accuracy", "roc_auc", "confusion"} <= set(cv["pooled_oof"])
    for f in cv["folds"]:
        assert set(METRICS) | {"fold", "n", "confusion"} <= set(f)
    assert set(metrics["roc"]) == {"fpr", "tpr", "auc"}
    assert set(metrics["calibration"]) >= {"bin_mean_pred", "bin_frac_pos",
                                           "bin_count", "brier", "method"}
    imp = metrics["importance"]
    for key in ("gain", "permutation", "shap_mean_abs"):
        assert len(imp[key]) == 35
    assert {"accuracy", "roc_auc"} <= set(metrics["baseline"]["logistic_regression_cv"])
    assert len(metrics["repeated_cv"]["seeds"]) == 10
    assert len(metrics["nested_cv"]["folds"]) == 5


def test_all_values_finite(metrics):
    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, float):
            assert math.isfinite(o)
    walk(metrics)


def test_fold_sizes_and_confusion(metrics):
    folds = metrics["cv"]["folds"]
    assert [f["n"] for f in folds] == [114, 114, 114, 114, 113]
    assert sum(f["n"] for f in folds) == 569
    for f in folds:
        assert int(np.sum(f["confusion"])) == f["n"]
    pooled = np.array(metrics["cv"]["pooled_oof"]["confusion"])
    assert pooled.sum() == 569
    assert pooled.sum(axis=1).tolist() == [357, 212]


def test_mean_and_std_match_folds(metrics):
    cv = metrics["cv"]
    for k in METRICS:
        vals = [f[k] for f in cv["folds"]]
        assert cv["mean"][k] == pytest.approx(np.mean(vals), abs=1e-12)
        assert cv["std"][k] == pytest.approx(np.std(vals), abs=1e-12)


def test_sensitivity_rows_present(metrics):
    sens = metrics["cv_per_fold_scale_pos_weight"]
    assert [f["n"] for f in sens["folds"]] == [114, 114, 114, 114, 113]
    assert 0.9 < sens["mean"]["accuracy"] <= 1.0
    nested = metrics["nested_cv"]
    assert 0.9 < nested["mean"]["accuracy"] <= 1.0


def test_importance_sorted_and_real(metrics):
    gain = metrics["importance"]["gain"]
    vals = [d["value"] for d in gain]
    assert vals == sorted(vals, reverse=True)
    # the old hand-typed chart had round values summing to 1.00
    assert gain[0]["feature"] == "perimeter_worst"
    assert gain[0]["value"] > 10


@pytest.mark.slow
def test_resume_numbers_reproduce(pipeline):
    # Linux values (GitHub Actions). Windows gives 0.978932 / 0.994384 with the same
    # pinned versions: one sample falls on the other side of the 0.5 threshold.
    block, _ = pipeline
    assert round(block["mean"]["accuracy"], 6) == 0.977162
    assert round(block["mean"]["roc_auc"], 6) == 0.993989
    assert [f["n"] for f in block["folds"]] == [114, 114, 114, 114, 113]


@pytest.mark.slow
def test_committed_metrics_match_pipeline(metrics, pipeline):
    block, _ = pipeline
    assert metrics["cv"]["mean"]["accuracy"] == pytest.approx(
        block["mean"]["accuracy"], abs=1e-12)
    assert metrics["cv"]["mean"]["roc_auc"] == pytest.approx(
        block["mean"]["roc_auc"], abs=1e-12)


@pytest.mark.slow
def test_pipeline_deterministic(pipeline):
    block, _ = pipeline
    X, y, _ = load_xy()
    again, _, _, _ = cv_block(X, y)
    assert json.dumps(block, sort_keys=True) == json.dumps(again, sort_keys=True)
