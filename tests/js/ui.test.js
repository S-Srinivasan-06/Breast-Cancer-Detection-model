import { test } from "node:test";
import assert from "node:assert/strict";
import { RAW_FEATURES } from "../../js/features.js";
import { parseDataCsv } from "../../js/data.js";
import {
  featuresInGroup, labelFor, decimalsForStep, niceStep, median, featureRanges, plausibilityWarnings,
  occlusionContributions, foldTable, importanceItems, labelName, pct,
} from "../../js/ui.js";
import { have, readJson, readText } from "./helpers.js";

const rows = parseDataCsv(readText("data.csv"));

test("data.csv parses to 569 rows, 357 B / 212 M, 30 features", () => {
  assert.equal(rows.length, 569);
  assert.equal(rows.filter((r) => r.label === 1).length, 212);
  assert.ok(rows.every((r) => r.raw.length === 30 && r.raw.every(Number.isFinite)));
});

test("groups, labels, steps", () => {
  assert.equal(featuresInGroup("mean").length, 10);
  assert.equal(featuresInGroup("se").length, 10);
  assert.equal(featuresInGroup("worst").length, 10);
  assert.equal(labelFor("concave points_worst"), "Concave points (worst)");
  assert.equal(decimalsForStep(0.1), 1);
  assert.equal(decimalsForStep(0.001), 3);
  assert.equal(decimalsForStep(1), 0);
  assert.equal(niceStep(0, 100), 0.2);
  assert.equal(median([1, 2, 3, 4]), 2.5);
});

test("featureRanges cover the data", () => {
  const r = featureRanges(rows);
  assert.equal(Object.keys(r).length, 30);
  assert.equal(r.radius_mean.min, 6.981);
  assert.equal(r.radius_mean.max, 28.11);
  assert.ok(r.area_mean.step > 0);
});

test("no dataset row triggers a plausibility warning; implausible input does", () => {
  for (const r of rows) assert.deepEqual(plausibilityWarnings(r.raw), [], `row ${r.id}`);
  const raw = rows[0].raw.slice();
  raw[RAW_FEATURES.indexOf("radius_worst")] = raw[RAW_FEATURES.indexOf("radius_mean")] - 1;
  assert.ok(plausibilityWarnings(raw).some((w) => /Radius \(worst\)/.test(w)));
  const raw2 = rows[0].raw.slice();
  raw2[RAW_FEATURES.indexOf("area_mean")] *= 3;
  assert.ok(plausibilityWarnings(raw2).some((w) => /area/i.test(w)));
});

test("occlusion: replacing a feature by its median changes the margin only where used", () => {
  // Stump on radius_mean (index 0): x < 10 ? -2 : 2
  const stump = { left: [1, -1, -1], right: [2, -1, -1], split_index: [0, 0, 0], split_condition: [10, 0, 0], default_left: [0, 0, 0], leaf: [0, -2, 2] };
  const model = { base_margin: 0, trees: [stump] };
  const raw = new Array(30).fill(1); raw[0] = 20;
  const medians = new Array(30).fill(1); medians[0] = 5;
  const c = occlusionContributions(model, raw, medians);
  assert.equal(c[0].name, "radius_mean");
  assert.equal(c[0].delta, 4);
  assert.ok(c.slice(1).every((x) => x.delta === 0));
});

test("foldTable, importanceItems, helpers", () => {
  const mk = (v) => ({ accuracy: v, roc_auc: v, precision: v, recall: v, f1: v });
  const metrics = {
    cv: { folds: [{ fold: 0, n: 114, ...mk(0.9) }, { fold: 1, n: 113, ...mk(0.8) }], mean: mk(0.85), std: mk(0.05) },
    importance: {
      gain: [{ feature: "a", value: 3 }, { feature: "b", value: 2 }],
      permutation: [{ feature: "c", mean: 0.1, std: 0.01 }],
      shap_mean_abs: [{ feature: "d", value: 1 }],
    },
  };
  const t = foldTable(metrics);
  assert.equal(t.head.length, 7);
  assert.deepEqual(t.rows[0].slice(0, 3), ["0", "114", "0.9000"]);
  assert.equal(t.mean[2], "0.8500");
  assert.equal(t.std[0], "Std");
  assert.deepEqual(importanceItems(metrics, "gain", 1), [{ name: "a", value: 3 }]);
  assert.deepEqual(importanceItems(metrics, "permutation"), [{ name: "c", value: 0.1, err: 0.01 }]);
  assert.equal(importanceItems(metrics, "shap")[0].name, "d");
  assert.equal(labelName("M"), "malignant");
  assert.equal(labelName(0), "benign");
  assert.equal(pct(0.1234), "12.3%");
});

test("foldTable works on the real metrics.json", () => {
  if (!have("model", "metrics.json")) throw new Error("model/metrics.json is missing; run evaluate.py");
  const m = readJson("model", "metrics.json");
  const t = foldTable(m);
  assert.equal(t.rows.length, m.cv.n_splits);
  assert.ok(!t.rows.flat().includes("n/a"));
  assert.ok(importanceItems(m, "gain").length > 0);
});
