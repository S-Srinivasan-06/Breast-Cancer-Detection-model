import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

from features import ENGINEERED, FEATURES, RAW, load_raw, load_xy


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_shape_and_labels(df):
    assert len(df) == 569
    assert df["diagnosis"].value_counts().to_dict() == {"B": 357, "M": 212}
    assert df["id"].is_unique


def test_thirty_numeric_features_no_nulls(df):
    assert len(RAW) == 30
    assert list(df[RAW].columns) == RAW
    assert all(pd.api.types.is_numeric_dtype(df[c]) for c in RAW)
    assert not df[RAW].isna().any().any()
    assert not df[["id", "diagnosis"]].isna().any().any()
    assert "Unnamed: 32" not in df.columns


def test_feature_layout():
    assert FEATURES == RAW + ENGINEERED and len(FEATURES) == 35
    X, y, ids = load_xy()
    assert X.shape == (569, 35) and list(X.columns) == FEATURES
    assert y.sum() == 212 and len(ids) == 569


def test_matches_sklearn_copy(df):
    bunch = load_breast_cancer()
    # sklearn column order: mean, error (=se), worst; same as data.csv order.
    # Label: sklearn uses 0 = malignant, 1 = benign.
    sk_malignant = (bunch.target == 0)
    assert np.array_equal((df["diagnosis"] == "M").to_numpy(), sk_malignant)
    np.testing.assert_allclose(df[RAW].to_numpy(), bunch.data, rtol=0, atol=1e-9)


def test_concave_points_zero_rows(df):
    zero = df[df["concave points_mean"] == 0]
    assert len(zero) == 13
    X, _, _ = load_xy()
    dens = X.loc[zero.index, "concavity_density"]
    assert dens.isna().all()  # 0/0
    assert not np.isinf(X.to_numpy()).any()
    assert X["concavity_density"].isna().sum() == 13
