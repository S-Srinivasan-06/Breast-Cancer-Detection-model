import { test } from "node:test";
import assert from "node:assert/strict";
import { evalTree, margin, predictFeatures, sigmoid } from "../../js/xgb.js";
import { engineer, FEATURES, RAW_FEATURES } from "../../js/features.js";

// Tree A: x0 < 0.5 ? (x1 < 2 ? 1 : -1) : 3 ; missing x0 goes right, missing x1 goes left.
const treeA = {
  left: [1, 3, -1, -1, -1],
  right: [2, 4, -1, -1, -1],
  split_index: [0, 1, 0, 0, 0],
  split_condition: [0.5, 2, 0, 0, 0],
  default_left: [0, 1, 0, 0, 0],
  leaf: [0, 0, 3, 1, -1],
};
const treeB = { left: [-1], right: [-1], split_index: [0], split_condition: [0], default_left: [0], leaf: [0.25] };
const model = { base_margin: -0.5, trees: [treeA, treeB] };

test("strict less-than split", () => {
  assert.equal(evalTree(treeA, [0.4, 1]), 1);
  assert.equal(evalTree(treeA, [0.4, 2]), -1);
  assert.equal(evalTree(treeA, [0.5, 0]), 3);
});

test("comparison is float32", () => {
  // 0.5000000001 is not representable in float32 and rounds to 0.5, so it is not < 0.5 and
  // 0.49999999999 rounds to 0.5 too: both go right, unlike a float64 comparison.
  assert.equal(evalTree(treeA, [0.49999999999, 1]), 3);
  const t = { ...treeA, split_condition: [0.1, 2, 0, 0, 0] };
  // float64 0.1 > float32(0.1) value, but both round identically so equal -> right
  assert.equal(evalTree(t, [0.1, 1]), 3);
});

test("NaN follows default direction, Infinity compares as a value", () => {
  assert.equal(evalTree(treeA, [NaN, 1]), 3);
  assert.equal(evalTree(treeA, [0.1, NaN]), 1);
  assert.equal(evalTree(treeA, [Infinity, 0]), 3);
  assert.equal(evalTree(treeA, [-Infinity, 0]), 1);
});

test("margin and probability", () => {
  assert.ok(Math.abs(margin(model, [0.4, 1]) - 0.75) < 1e-12);
  const r = predictFeatures(model, [0.4, 1]);
  assert.ok(Math.abs(r.proba - sigmoid(0.75)) < 1e-12);
  assert.equal(r.label, 1);
  assert.equal(predictFeatures(model, [0.4, 5]).label, 0);
});

test("feature spec", () => {
  assert.equal(RAW_FEATURES.length, 30);
  assert.equal(FEATURES.length, 35);
  assert.equal(RAW_FEATURES[0], "radius_mean");
  assert.equal(RAW_FEATURES[7], "concave points_mean");
  assert.equal(RAW_FEATURES[29], "fractal_dimension_worst");
});

test("engineered features incl. division by zero", () => {
  const raw = RAW_FEATURES.map((_, i) => i + 1);
  const f = engineer(raw);
  const I = (n) => RAW_FEATURES.indexOf(n);
  assert.equal(f.length, 35);
  assert.equal(f[30], raw[I("area_mean")] / raw[I("perimeter_mean")]);
  assert.equal(f[31], raw[I("area_mean")] / raw[I("radius_mean")] ** 2);
  assert.equal(f[32], raw[I("radius_worst")] - raw[I("radius_mean")]);
  assert.equal(f[33], raw[I("texture_worst")] - raw[I("texture_mean")]);
  assert.equal(f[34], raw[I("concavity_mean")] / raw[I("concave points_mean")]);
  const z = raw.slice(); z[I("concave points_mean")] = 0;
  assert.equal(engineer(z)[34], Infinity);
  z[I("concavity_mean")] = 0;
  assert.ok(Number.isNaN(engineer(z)[34]));
  assert.throws(() => engineer([1, 2]));
});
