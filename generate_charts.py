"""Regenerates every PNG in charts/ from data.csv and model/metrics.json.

Usage: python generate_charts.py [--out DIR]    (default: charts)

Dataset charts come straight from data.csv. Model charts (feature
importance, permutation importance, ROC, calibration, confusion matrix) read
model/metrics.json (written by evaluate.py); the SHAP summary refits the
booster on all 569 rows and draws shap's beeswarm.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data.csv")
METRICS_PATH = os.path.join(HERE, "model", "metrics.json")

# --- Shared style ---------------------------------------------------------
BG = "#fdf8f2"
GRID = "#e8e0d6"
BEN = "#6dbf88"
MAL = "#c0624a"
TITLE_COLOR = "#8b2a2a"
NEUTRAL = "#7a6f66"


def apply_style(fig, ax):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8beb4")
    ax.tick_params(colors="#555555")
    ax.xaxis.label.set_color("#444444")
    ax.yaxis.label.set_color("#444444")
    ax.title.set_color(TITLE_COLOR)
    ax.title.set_fontweight("bold")


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=130, facecolor=BG)
    plt.close(fig)
    print("Saved", name)


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns=["id", "Unnamed: 32"], errors="ignore")


def load_metrics():
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


# --- Dataset charts -------------------------------------------------------
def hist_chart(df, out_dir, name, col, bins, xlabel, title, label):
    ben, mal = df[df["diagnosis"] == "B"], df[df["diagnosis"] == "M"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    edges = np.linspace(df[col].min(), df[col].max(), bins)
    ax.hist(ben[col], bins=edges, alpha=0.65, color=BEN,
            label=f"Benign ({label})", zorder=3)
    ax.hist(mal[col], bins=edges, alpha=0.65, color=MAL,
            label=f"Malignant ({label})", zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cell Sample Count")
    ax.set_title(title)
    ax.legend(framealpha=0.9, facecolor=BG)
    apply_style(fig, ax)
    save(fig, out_dir, name)


def radius_area_chart(df, out_dir):
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for cls, color, label in (("B", BEN, "Benign"), ("M", MAL, "Malignant")):
        sub = df[df["diagnosis"] == cls]
        ax.scatter(sub["radius_mean"], sub["area_mean"], s=28, alpha=0.65,
                   color=color, label=label, zorder=3)
    ax.set_xlabel("Radius Mean")
    ax.set_ylabel("Area Mean")
    ax.set_title("Nuclear Radius vs. Total Enclosed Surface Area")
    ax.legend(framealpha=0.9, facecolor=BG)
    apply_style(fig, ax)
    save(fig, out_dir, "radius_area_group.png")


def boxplot_chart(df, out_dir):
    features = ["radius_mean", "texture_mean", "perimeter_mean",
                "area_mean", "concavity_mean", "concave points_mean"]
    labels = ["Radius", "Texture", "Perimeter", "Area", "Concavity",
              "Concave Pts"]
    norm = pd.DataFrame(MinMaxScaler().fit_transform(df[features]),
                        columns=features)
    norm["diagnosis"] = df["diagnosis"].values
    b_data = [norm[norm["diagnosis"] == "B"][f].values for f in features]
    m_data = [norm[norm["diagnosis"] == "M"][f].values for f in features]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    pos_b = np.arange(len(features)) * 2.4
    pos_m = pos_b + 0.9
    ax.boxplot(b_data, positions=pos_b, widths=0.7, patch_artist=True,
               boxprops=dict(facecolor=BEN + "99", color=BEN),
               medianprops=dict(color="#2a6e45", linewidth=2),
               whiskerprops=dict(color=BEN), capprops=dict(color=BEN),
               flierprops=dict(marker="o", color=BEN, alpha=0.3, markersize=3))
    ax.boxplot(m_data, positions=pos_m, widths=0.7, patch_artist=True,
               boxprops=dict(facecolor=MAL + "99", color=MAL),
               medianprops=dict(color="#7a2018", linewidth=2),
               whiskerprops=dict(color=MAL), capprops=dict(color=MAL),
               flierprops=dict(marker="o", color=MAL, alpha=0.3, markersize=3))
    ax.set_xticks(pos_b + 0.45)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Normalised Value (0–1)")
    ax.set_title("Feature Distribution by Class (Normalised)")
    ax.legend(handles=[mpatches.Patch(color=BEN, label="Benign"),
                       mpatches.Patch(color=MAL, label="Malignant")],
              facecolor=BG, framealpha=0.9)
    apply_style(fig, ax)
    save(fig, out_dir, "boxplot_comparison.png")


# --- Model charts ---------------------------------------------------------
def barh_chart(out_dir, name, names, values, title, xlabel, errors=None):
    names, values = names[::-1], values[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh(names, values, xerr=None if errors is None else errors[::-1],
            color=MAL, alpha=0.85, ecolor=NEUTRAL, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    apply_style(fig, ax)
    ax.grid(axis="y", visible=False)
    save(fig, out_dir, name)


def gain_chart(m, out_dir):
    top = m["importance"]["gain"][:15]
    barh_chart(out_dir, "feature_importance.png",
               [d["feature"] for d in top], [d["value"] for d in top],
               "XGBoost gain, refit on all 569 rows (top 15 of 35)",
               "Average gain per split")


def permutation_chart(m, out_dir):
    top = m["importance"]["permutation"][:15]
    barh_chart(out_dir, "permutation_importance.png",
               [d["feature"] for d in top], [d["mean"] for d in top],
               "Permutation importance on held-out folds (top 15 of 35)",
               "Decrease in ROC-AUC when the feature is shuffled",
               errors=[d["std"] for d in top])


def roc_chart(m, out_dir):
    roc = m["roc"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(roc["fpr"], roc["tpr"], color=MAL, linewidth=2.2, zorder=3,
            label=f"Pooled out-of-fold (AUC = {roc['auc']:.4f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1,
            label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve, 5-fold stratified CV")
    ax.legend(loc="lower right", facecolor=BG, framealpha=0.9)
    apply_style(fig, ax)
    save(fig, out_dir, "roc_curve.png")


def calibration_chart(m, out_dir):
    cal = m["calibration"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1,
            label="Perfectly calibrated")
    ax.plot(cal["bin_mean_pred"], cal["bin_frac_pos"], marker="o",
            color=MAL, linewidth=2, zorder=3,
            label=f"Out-of-fold, 10 quantile bins (Brier = {cal['brier']:.4f})")
    ax.set_xlabel("Mean predicted probability (malignant)")
    ax.set_ylabel("Observed fraction malignant")
    ax.set_title("Calibration of raw XGBoost probabilities")
    ax.legend(loc="upper left", facecolor=BG, framealpha=0.9, fontsize=8)
    apply_style(fig, ax)
    save(fig, out_dir, "calibration.png")


def confusion_chart(m, out_dir):
    cm = np.array(m["cv"]["pooled_oof"]["confusion"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Reds", vmin=0, vmax=cm.max() * 1.1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=18, color="white" if cm[i, j] > cm.max() / 2
                    else "#333333")
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix, pooled out-of-fold (n = 569)")
    fig.patch.set_facecolor(BG)
    ax.title.set_color(TITLE_COLOR)
    ax.title.set_fontweight("bold")
    save(fig, out_dir, "confusion_matrix.png")


def shap_chart(out_dir):
    import shap
    from evaluate import fit_final
    from features import load_xy
    X, y, _ = load_xy()
    model = fit_final(X, y)
    sv = shap.TreeExplainer(model).shap_values(X)
    plt.figure(figsize=(9.5, 7))
    shap.summary_plot(sv, X, max_display=15, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP summary, booster refit on all 569 rows (log-odds)",
                 color=TITLE_COLOR, fontweight="bold")
    fig.patch.set_facecolor(BG)
    save(fig, out_dir, "shap_summary.png")


def main(out_dir="charts"):
    os.makedirs(out_dir, exist_ok=True)
    df = load_data()
    hist_chart(df, out_dir, "smoothness_group.png", "smoothness_mean", 30,
               "Smoothness Mean (Surface Uniformity)",
               "Nuclear Smoothness Distribution (Surface Uniformity)",
               "Smoothness")
    hist_chart(df, out_dir, "symmetry_group.png", "symmetry_mean", 28,
               "Symmetry Mean", "Nuclear Symmetry Distribution", "Symmetry")
    hist_chart(df, out_dir, "compactness_group.png", "compactness_mean", 30,
               "Compactness Mean (Perimeter²/Area − 1)",
               "Nuclear Compactness Distribution", "Compactness")
    hist_chart(df, out_dir, "concavity_group.png", "concavity_mean", 30,
               "Concavity Mean (Indentation Severity)",
               "Nuclear Concavity Distribution (Severity of Contour "
               "Indentations)", "Concavity")
    hist_chart(df, out_dir, "texture_group.png", "texture_mean", 30,
               "Texture Mean (Gray-scale Variation)",
               "Cell Nuclear Texture Distribution (Gray-scale Standard "
               "Deviation)", "Mean Texture")
    hist_chart(df, out_dir, "perimeter_group.png", "perimeter_mean", 30,
               "Perimeter Mean", "Nuclear Perimeter Size (Boundary "
               "Circumference)", "Mean Perimeter")
    radius_area_chart(df, out_dir)
    boxplot_chart(df, out_dir)

    m = load_metrics()
    gain_chart(m, out_dir)
    permutation_chart(m, out_dir)
    roc_chart(m, out_dir)
    calibration_chart(m, out_dir)
    confusion_chart(m, out_dir)
    shap_chart(out_dir)
    print("All charts generated.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="charts", help="output directory")
    main(ap.parse_args().out)
