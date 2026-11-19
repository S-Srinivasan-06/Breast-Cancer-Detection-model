import json
import math
import os

import numpy as np
import pytest
import xgboost
from xgboost import XGBClassifier

from export_model import evaluate_browser_model, predict_proba_ref
from features import FEATURES, RAW, add_engineered, load_raw, load_xy

MODEL_DIR = "model"


def load(name):
    with open(os.path.join(MODEL_DIR, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def bm():
    return load("browser_model.json")


@pytest.fixture(scope="module")
def xgb_model():
    m = XGBClassifier()
    m.load_model(os.path.join(MODEL_DIR, "xgb_model.json"))
    return m


@pytest.fixture(scope="module")
def data():
    return load_xy()


def test_format_and_tree_count(bm):
    assert bm["format"] == "bcd-xgb-v1"
    assert bm["objective"] == "binary:logistic"
    assert bm["feature_names"] == FEATURES
    assert len(bm["trees"]) == 746
    t = bm["trees"][0]
    assert set(t) == {"left", "right", "split_index", "split_condition",
                      "default_left", "leaf"}
    assert len({len(v) for v in t.values()}) == 1


def test_size_under_limit():
    assert os.path.getsize(os.path.join(MODEL_DIR, "browser_model.json")) < 1.5e6


def test_base_margin_matches_output_margin(bm, xgb_model, data):
    X, _, _ = data
    margin = xgb_model.get_booster().predict(xgboost.DMatrix(X), output_margin=True)
    # all-leaf contribution: output_margin - sum(leaves) must equal base_margin
    leaf_sum = np.array([
        evaluate_browser_model({**bm, "base_margin": 0.0}, X.iloc[i].to_numpy())
        for i in range(0, len(X), 40)])
    np.testing.assert_allclose(margin[::40] - leaf_sum, bm["base_margin"], atol=1e-4)


def test_reference_matches_xgboost_on_all_rows(bm, xgb_model, data):
    X, _, _ = data
    proba = xgb_model.predict_proba(X)[:, 1]
    labels = xgb_model.predict(X)
    ref = np.array([predict_proba_ref(bm, X.iloc[i].to_numpy())[1]
                    for i in range(len(X))])
    assert np.max(np.abs(ref - proba)) <= 1e-6
    assert np.array_equal((ref > 0.5).astype(int), labels)


def test_float32_sum_is_bit_exact(bm, xgb_model, data):
    X, _, _ = data
    margin = xgb_model.get_booster().predict(xgboost.DMatrix(X), output_margin=True)
    ref = np.array([evaluate_browser_model(bm, X.iloc[i].to_numpy(), float32_sum=True)
                    for i in range(len(X))])
    assert np.array_equal(ref.astype(np.float32), margin)


def test_fixture_covers_all_rows_and_nan_rows(bm, data):
    fx = load("parity_fixture.json")
    assert fx["n_rows"] == 569 and len(fx["rows"]) == 569
    assert fx["feature_names"] == RAW
    raw = load_raw()
    by_id = {r["id"]: r for r in fx["rows"]}
    assert len(by_id) == 569
    zero_ids = raw.loc[raw["concave points_mean"] == 0, "id"].tolist()
    assert len(zero_ids) == 13
    for i in zero_ids:
        row = by_id[i]
        assert row["features"][RAW.index("concave points_mean")] == 0
        assert row["engineered_py"][-1] is None  # NaN encoded as null
    # fixture raw values -> engineered in Python -> reference evaluator
    for r in fx["rows"]:
        assert len(r["features"]) == 30
        feats = add_engineered(
            __import__("pandas").DataFrame([r["features"]], columns=RAW))[FEATURES]
        m, p = predict_proba_ref(bm, feats.iloc[0].to_numpy())
        assert abs(p - r["proba_py"]) <= 1e-6
        assert (p > 0.5) == bool(r["label_py"])


def test_mutated_leaf_breaks_parity(bm, data):
    X, _, _ = data
    fx = load("parity_fixture.json")
    mutated = json.loads(json.dumps(bm))
    t = mutated["trees"][0]
    t["leaf"] = [v + 0.5 if t["left"][i] == -1 else v
                 for i, v in enumerate(t["leaf"])]
    diffs = [abs(predict_proba_ref(mutated, X.iloc[i].to_numpy())[1]
                 - fx["rows"][i]["proba_py"]) for i in range(20)]
    assert max(diffs) > 1e-3


def test_infinity_is_compared_as_float(bm, xgb_model, data):
    """predict_proba compares +/-inf as ordinary floats; so does the evaluator."""
    X, _, _ = data
    col = FEATURES.index("concavity_density")
    for v in (np.inf, -np.inf, np.nan):
        for i in (0, 100, 300):
            row = X.iloc[[i]].copy()
            row.iloc[0, col] = v
            p = xgb_model.predict_proba(row)[0, 1]
            _, q = predict_proba_ref(bm, row.iloc[0].to_numpy())
            assert abs(p - q) <= 1e-6


def test_dmatrix_rejects_inf(data):
    X, _, _ = data
    row = X.iloc[[0]].copy()
    row.iloc[0, FEATURES.index("concavity_density")] = np.inf
    with pytest.raises(Exception):
        xgboost.DMatrix(row)


def test_presets_are_real_rows():
    pr = load("presets.json")
    raw = load_raw().set_index("id")
    fx = {r["id"]: r for r in load("parity_fixture.json")["rows"]}
    assert set(pr["presets"]) == {"confident_benign", "confident_malignant",
                                  "borderline"}
    for p in pr["presets"].values():
        assert p["id"] in raw.index
        assert raw.loc[p["id"], "diagnosis"] == p["true_label"]
        assert list(p["features"]) == RAW
        for f in RAW:
            assert p["features"][f] == pytest.approx(raw.loc[p["id"], f])
        assert p["proba"] == fx[p["id"]]["proba_py"]
    b = pr["presets"]
    assert b["confident_benign"]["proba"] < 0.05
    assert b["confident_malignant"]["proba"] > 0.95
    closest = min(abs(r["proba_py"] - 0.5)
                  for r in load("parity_fixture.json")["rows"])
    assert abs(b["borderline"]["proba"] - 0.5) == pytest.approx(closest)
    assert set(pr["feature_ranges"]) == set(RAW)
    for r in pr["feature_ranges"].values():
        assert r["min"] <= r["median"] <= r["max"] and r["step"] > 0
        assert math.isfinite(r["step"])
