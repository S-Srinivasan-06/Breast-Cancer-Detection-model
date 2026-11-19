import { test } from "node:test";
import assert from "node:assert/strict";
import { predict } from "../../js/xgb.js";
import { RAW_FEATURES } from "../../js/features.js";
import { parseDataCsv } from "../../js/data.js";
import { normalizePresets } from "../../js/ui.js";
import { have, readJson, readText } from "./helpers.js";

if (!(have("model", "presets.json") && have("model", "browser_model.json") && have("model", "parity_fixture.json"))) {
  throw new Error("model artifacts are missing; run export_model.py");
}
const skip = false;

test("presets are real data.csv rows and the JS prediction equals the Python fixture", { skip }, () => {
  const model = readJson("model", "browser_model.json");
  const raw = readJson("model", "presets.json");
  const fixture = new Map(readJson("model", "parity_fixture.json").rows.map((r) => [Number(r.id), r]));
  const rows = new Map(parseDataCsv(readText("data.csv")).map((r) => [r.id, r]));
  const presets = normalizePresets(raw);
  assert.equal(presets.length, 3);
  assert.deepEqual(presets.map((p) => p.key), ["confident_benign", "confident_malignant", "borderline"]);
  for (const p of presets) {
    const row = rows.get(p.id);
    assert.ok(row, `preset id ${p.id} not in data.csv`);
    // preset feature values equal the data.csv row
    const f = raw.presets[p.key].features;
    RAW_FEATURES.forEach((n, i) => assert.equal(f[n], row.raw[i], `${p.key} ${n}`));
    const out = predict(model, row.raw);
    const ref = fixture.get(p.id);
    assert.ok(Math.abs(out.proba - ref.proba_py) <= 1e-6);
    assert.ok(Math.abs(out.proba - p.proba) <= 1e-6);
    assert.equal(out.label, ref.label_py);
  }
});

test("normalizePresets accepts list and keyed shapes", () => {
  assert.deepEqual(normalizePresets({ presets: { a: { id: 1, true_label: "B", proba: 0.1 } } }),
    [{ key: "a", id: 1, label: "B", proba: 0.1 }]);
  assert.deepEqual(normalizePresets([{ kind: "x", id: "2", label: 1, proba: 0.9 }]),
    [{ key: "x", id: 2, label: 1, proba: 0.9 }]);
  assert.deepEqual(normalizePresets({ note: "hi", feature_ranges: {} }), []);
});
