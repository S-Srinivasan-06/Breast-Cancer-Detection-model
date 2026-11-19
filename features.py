"""Single source of truth for the dataset schema and engineered features."""
import numpy as np
import pandas as pd

RAW = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave points_se", "symmetry_se",
    "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave points_worst", "symmetry_worst", "fractal_dimension_worst",
]
ENGINEERED = [
    "area_to_perimeter", "circularity", "radius_growth",
    "texture_variance", "concavity_density",
]
FEATURES = RAW + ENGINEERED
DATA_PATH = "data.csv"


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the five engineered columns appended.

    concavity_density = concavity_mean / concave points_mean divides by zero
    on 13 rows: 0/0 gives NaN and x/0 gives +inf (numpy semantics).
    """
    out = df.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["area_to_perimeter"] = out["area_mean"] / out["perimeter_mean"]
        out["circularity"] = out["area_mean"] / (out["radius_mean"] ** 2)
        out["radius_growth"] = out["radius_worst"] - out["radius_mean"]
        out["texture_variance"] = out["texture_worst"] - out["texture_mean"]
        out["concavity_density"] = out["concavity_mean"] / out["concave points_mean"]
    return out


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """Load data.csv; drops id/Unnamed: 32, keeps id as a separate column."""
    df = pd.read_csv(path)
    df = df.drop(columns=["Unnamed: 32"], errors="ignore")
    return df


def load_xy(path: str = DATA_PATH):
    """Return (X with FEATURES columns, y with M=1/B=0, ids)."""
    df = load_raw(path)
    y = (df["diagnosis"] == "M").astype(int)
    ids = df["id"].copy()
    X = add_engineered(df[RAW])[FEATURES]
    return X, y, ids
