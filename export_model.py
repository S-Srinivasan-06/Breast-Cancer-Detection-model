"""Fit the shipped booster on all 569 rows and export it for the browser.

Writes into model/:
  xgb_model.json      native XGBoost save_model output
  browser_model.json  compact tree arrays (format bcd-xgb-v1)
  parity_fixture.json 30 raw values per row + XGBoost margin/proba/label
  presets.json        three real dataset rows + slider ranges

Also holds the pure-Python reference evaluator of browser_model.json that the
tests compare against XGBoost (and that the JS evaluator mirrors).
"""
import json
import math
import os

import numpy as np
import xgboost

from evaluate import fit_final
from features import ENGINEERED, FEATURES, RAW, add_engineered, load_raw, load_xy

MODEL_DIR = "model"
FORMAT = "bcd-xgb-v1"

NOTES = (
    "margin = base_margin + sum of one leaf value per tree; "
    "p_malignant = 1/(1+exp(-margin)); label = 1 (malignant) if "
    "p_malignant > 0.5. Walk each tree from node 0: a non-leaf goes left when "
    "float32(x[split_index]) < float32(split_condition) (strict), otherwise "
    "right; a NaN value follows default_left (1 = left). Nodes with "
    "left == -1 are leaves and their value is in leaf. Engineered feature "
    "concavity_density = concavity_mean / concave points_mean is NaN on the "
    "13 rows where concave points_mean == 0 (0/0), which XGBoost treats as "
    "missing. +/-Infinity (e.g. concavity_mean > 0 with concave points_mean "
    "== 0) is not missing: XGBoost's predict_proba compares it as an "
    "ordinary float (+inf goes right, -inf goes left; checked on 3.4.1, "
    "though xgboost.DMatrix rejects inf), and so does this contract. The "
    "dataset itself only produces NaN (13 rows). Summing leaves in float32 "
    "(Math.fround after each add) reproduces XGBoost margins bit for bit; "
    "double sums agree to "
    "~4e-7 in probability. Input "
    "order is feature_names (30 raw then 5 engineered)."
)


def native_trees(booster):
    """Parse trees out of the native JSON dump of the booster."""
    cfg = json.loads(booster.save_raw(raw_format="json"))
    gb = cfg["learner"]["gradient_booster"]
    trees = gb["model"]["trees"]
    return cfg, trees


def to_browser(model):
    booster = model.get_booster()
    cfg, trees = native_trees(booster)
    raw_bs = cfg["learner"]["learner_model_param"]["base_score"]
    # XGBoost 3.x stores base_score as a probability, e.g. "[5E-1]"
    base_score = float(str(raw_bs).strip("[]"))
    base_margin = math.log(base_score / (1.0 - base_score))
    out_trees = []
    for t in trees:
        left = [int(v) for v in t["left_children"]]
        cond = [float(v) for v in t["split_conditions"]]
        leaf = [cond[i] if left[i] == -1 else 0.0 for i in range(len(left))]
        out_trees.append({
            "left": left,
            "right": [int(v) for v in t["right_children"]],
            "split_index": [int(v) for v in t["split_indices"]],
            "split_condition": cond,
            "default_left": [int(v) for v in t["default_left"]],
            "leaf": leaf,
        })
    return {
        "format": FORMAT,
        "xgboost_version": xgboost.__version__,
        "objective": "binary:logistic",
        "feature_names": list(FEATURES),
        "base_margin": base_margin,
        "notes": NOTES,
        "trees": out_trees,
    }


def evaluate_browser_model(bm, features, float32_sum=False):
    """Reference evaluator: 35 feature values (float, NaN allowed) -> margin.

    Default sums leaves in double precision (max |dp| vs XGBoost ~4e-7).
    float32_sum=True mimics XGBoost's float32 accumulation and reproduces its
    margins bit for bit (JS can do the same with Math.fround).
    """
    x = np.asarray(features, dtype=np.float32)
    f32 = np.float32
    margin = f32(bm["base_margin"]) if float32_sum else bm["base_margin"]
    for t in bm["trees"]:
        i = 0
        while t["left"][i] != -1:
            v = x[t["split_index"][i]]
            if np.isnan(v):
                go_left = bool(t["default_left"][i])
            else:
                go_left = bool(v < np.float32(t["split_condition"][i]))
            i = t["left"][i] if go_left else t["right"][i]
        margin = f32(margin + f32(t["leaf"][i])) if float32_sum else margin + t["leaf"][i]
    return float(margin)


def predict_proba_ref(bm, features, float32_sum=False):
    m = evaluate_browser_model(bm, features, float32_sum)
    return m, 1.0 / (1.0 + math.exp(-m))


def _num(v):
    """JSON-safe float (NaN -> None)."""
    v = float(v)
    return None if math.isnan(v) else v


def build_fixture(model, X, ids, y):
    margins = model.get_booster().predict(
        xgboost.DMatrix(X), output_margin=True)
    proba = model.predict_proba(X)[:, 1]
    labels = model.predict(X)
    raw = load_xy()[0][RAW]
    eng = X[ENGINEERED]
    rows = []
    for i in range(len(X)):
        rows.append({
            "id": int(ids.iloc[i]),
            "features": [float(v) for v in raw.iloc[i]],
            "engineered_py": [_num(v) for v in eng.iloc[i]],
            "margin_py": float(margins[i]),
            "proba_py": float(proba[i]),
            "label_py": int(labels[i]),
            "label_true": int(y.iloc[i]),
        })
    return {
        "encoding": "features = the 30 raw values in feature_names order "
                    "(no NaN/inf). engineered_py = the 5 engineered values "
                    "computed by Python, NaN encoded as null. margin_py / "
                    "proba_py / label_py come from XGBoost itself "
                    "(output_margin, predict_proba[:, 1], predict).",
        "feature_names": list(RAW),
        "engineered_names": list(ENGINEERED),
        "n_rows": len(rows),
        "rows": rows,
    }


def nice_step(lo, hi):
    span = hi - lo
    return float(10 ** math.floor(math.log10(span / 200.0)))


def build_presets(fixture, df_raw):
    rows = fixture["rows"]
    benign = [r for r in rows if r["label_true"] == 0]
    malignant = [r for r in rows if r["label_true"] == 1]
    picks = {
        "confident_benign": min(benign, key=lambda r: r["proba_py"]),
        "confident_malignant": max(malignant, key=lambda r: r["proba_py"]),
        "borderline": min(rows, key=lambda r: abs(r["proba_py"] - 0.5)),
    }
    presets = {}
    for name, r in picks.items():
        presets[name] = {
            "id": r["id"],
            "true_label": "M" if r["label_true"] else "B",
            "proba": r["proba_py"],
            "features": dict(zip(RAW, r["features"])),
        }
    ranges = {}
    for f in RAW:
        col = df_raw[f]
        lo, hi = float(col.min()), float(col.max())
        ranges[f] = {"min": lo, "max": hi, "median": float(col.median()),
                     "step": nice_step(lo, hi)}
    return {
        "note": "Real rows of data.csv. proba comes from the booster refit on "
                "all 569 rows, so it is an in-sample probability.",
        "presets": presets,
        "feature_ranges": ranges,
    }


def dump(obj, path, indent=None):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=indent, allow_nan=False,
                  separators=(",", ":") if indent is None else None)
        f.write("\n")


def main(out_dir=MODEL_DIR):
    os.makedirs(out_dir, exist_ok=True)
    X, y, ids = load_xy()
    model = fit_final(X, y)
    model.save_model(os.path.join(out_dir, "xgb_model.json"))

    bm = to_browser(model)
    margins = model.get_booster().predict(xgboost.DMatrix(X), output_margin=True)
    ref = np.array([evaluate_browser_model(bm, X.iloc[i].to_numpy())
                    for i in range(len(X))])
    if np.max(np.abs(ref - margins)) > 1e-4:
        raise SystemExit("reference evaluator does not match XGBoost margins")
    dump(bm, os.path.join(out_dir, "browser_model.json"))

    fixture = build_fixture(model, X, ids, y)
    dump(fixture, os.path.join(out_dir, "parity_fixture.json"))
    df_raw = load_raw()
    dump(build_presets(fixture, df_raw),
         os.path.join(out_dir, "presets.json"), indent=1)

    size = os.path.getsize(os.path.join(out_dir, "browser_model.json"))
    print("trees: %d  browser_model.json: %.0f KB" % (len(bm["trees"]), size / 1024))
    print("max |margin diff| reference vs xgboost: %.3g" %
          np.max(np.abs(ref - margins)))


if __name__ == "__main__":
    main()
