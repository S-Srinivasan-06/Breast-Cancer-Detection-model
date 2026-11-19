// Minimal XGBoost tree evaluator for model/browser_model.json
// (format "bcd-xgb-v1"). No DOM, no globals; usable from a browser module or node.
//
// Semantics (matching XGBoost): feature value and split threshold are compared as
// float32; go left when value < threshold, else right; NaN (missing) follows the
// node's default direction. Infinity is a real value and compares normally.

import { engineer } from "./features.js";

const fround = Math.fround;

export function evalTree(tree, x) {
  const { left, right, split_index: si, split_condition: sc, default_left: dl, leaf } = tree;
  let n = 0;
  while (left[n] !== -1) {
    const v = x[si[n]];
    if (Number.isNaN(v)) n = dl[n] ? left[n] : right[n];
    else n = fround(v) < fround(sc[n]) ? left[n] : right[n];
  }
  return leaf[n];
}

// x: array of 35 engineered-inclusive feature values in model.feature_names order.
export function margin(model, x) {
  let m = model.base_margin;
  for (const t of model.trees) m += evalTree(t, x);
  return m;
}

export function sigmoid(m) {
  return 1 / (1 + Math.exp(-m));
}

export function predictFeatures(model, x) {
  const m = margin(model, x);
  const proba = sigmoid(m);
  return { margin: m, proba, label: proba > 0.5 ? 1 : 0 };
}

// Full pipeline from the 30 raw values: engineer, then evaluate.
export function predict(model, raw) {
  return predictFeatures(model, engineer(raw));
}
