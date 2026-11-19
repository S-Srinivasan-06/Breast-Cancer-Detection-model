// Browser-vs-XGBoost parity: 30 RAW values of all 569 rows -> JS feature engineering +
// tree evaluation must match the Python probabilities (model/parity_fixture.json).
import { test } from "node:test";
import assert from "node:assert/strict";
import { predict } from "../../js/xgb.js";
import { engineer, RAW_FEATURES } from "../../js/features.js";
import { parseDataCsv } from "../../js/data.js";
import { have, readJson, readText } from "./helpers.js";

const ready = have("model", "browser_model.json") && have("model", "parity_fixture.json");
// The model artifacts are committed. A missing file is a failure, never a silent skip,
// so CI cannot go green without parity coverage.
if (!ready) throw new Error("model/browser_model.json or model/parity_fixture.json is missing; run export_model.py");
const skip = false;

function load() {
  const model = readJson("model", "browser_model.json");
  const fixture = readJson("model", "parity_fixture.json");
  const rows = parseDataCsv(readText("data.csv"));
  const list = Array.isArray(fixture) ? fixture : fixture.rows;
  const byId = new Map(list.map((r) => [Number(r.id), r]));
  return { model, rows, byId };
}

function compare(model, rows, byId) {
  let maxDp = 0, labelMismatch = 0, missing = 0;
  for (const r of rows) {
    const ref = byId.get(r.id);
    if (!ref) { missing++; continue; }
    const out = predict(model, r.raw);
    maxDp = Math.max(maxDp, Math.abs(out.proba - ref.proba_py));
    if (out.label !== ref.label_py) labelMismatch++;
  }
  return { maxDp, labelMismatch, missing };
}

test("fixture covers all 569 rows and the 13 concave-points==0 rows", { skip }, () => {
  const { rows, byId } = load();
  assert.equal(rows.length, 569);
  assert.equal(byId.size, 569);
  const zi = RAW_FEATURES.indexOf("concave points_mean");
  const zero = rows.filter((r) => r.raw[zi] === 0);
  assert.equal(zero.length, 13);
  for (const r of zero) assert.ok(byId.has(r.id));
  // engineered concavity_density really is non-finite on those rows
  for (const r of zero) assert.ok(!Number.isFinite(engineer(r.raw)[34]));
});

test("JS matches XGBoost on all 569 rows (|dp| <= 1e-6, identical labels)", { skip }, () => {
  const { model, rows, byId } = load();
  const { maxDp, labelMismatch, missing } = compare(model, rows, byId);
  assert.equal(missing, 0);
  assert.equal(labelMismatch, 0);
  assert.ok(maxDp <= 1e-6, `max |dp| = ${maxDp}`);
});

test("feature names in the model match the JS spec", { skip }, () => {
  const { model } = load();
  const js = engineer(parseDataCsv(readText("data.csv"))[0].raw).length;
  assert.equal(model.feature_names.length, js);
  assert.deepEqual(model.feature_names.slice(0, 30), RAW_FEATURES);
});

test("mutation guard: perturbing a leaf or a threshold breaks parity", { skip }, () => {
  const { model, rows, byId } = load();
  const base = compare(model, rows, byId);
  assert.ok(base.maxDp <= 1e-6);

  const leafMut = structuredClone(model);
  const t0 = leafMut.trees[0];
  const li = t0.left.findIndex((l) => l === -1);
  t0.leaf[li] += 0.05;
  assert.ok(compare(leafMut, rows, byId).maxDp > 1e-6, "leaf mutation not detected");

  // Shift every root split threshold so some rows change branch.
  const thrMut = structuredClone(model);
  for (const t of thrMut.trees) t.split_condition[0] *= 1.3;
  const r = compare(thrMut, rows, byId);
  assert.ok(r.maxDp > 1e-6, "threshold mutation not detected");

  // Flipping default direction must matter on the NaN rows (via at least the model output).
  const dirMut = structuredClone(model);
  for (const t of dirMut.trees) t.default_left = t.default_left.map((d) => 1 - d);
  const zi = RAW_FEATURES.indexOf("concave points_mean");
  const zero = rows.filter((x) => x.raw[zi] === 0 && Number.isNaN(engineer(x.raw)[34]));
  const diffs = zero.filter((x) => Math.abs(predict(dirMut, x.raw).proba - byId.get(x.id).proba_py) > 1e-6);
  assert.ok(zero.length === 0 || diffs.length > 0, "default-direction flip never changes a NaN row");
});
