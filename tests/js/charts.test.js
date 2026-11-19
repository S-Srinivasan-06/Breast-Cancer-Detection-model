import { test } from "node:test";
import assert from "node:assert/strict";
import {
  binIndex, histogramBins, percentileRank, sortedCopy, scaleLinear, linePath, rocPath, esc, fmt,
  gaugeSvg, histogramSvg, scatterSvg, importanceBarsSvg, rocSvg, confusionSvg, calibrationSvg, sortByAbs,
} from "../../js/charts.js";

test("binIndex edges", () => {
  assert.equal(binIndex(0, 0, 10, 5), 0);
  assert.equal(binIndex(10, 0, 10, 5), 4);
  assert.equal(binIndex(4, 0, 10, 5), 2);
  assert.equal(binIndex(-1, 0, 10, 5), -1);
  assert.equal(binIndex(NaN, 0, 10, 5), -1);
  assert.equal(binIndex(3, 3, 3, 5), 0);
});

test("histogramBins conserves in-range counts", () => {
  const v = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  const c = histogramBins(v, 0, 10, 5);
  assert.deepEqual(c, [2, 2, 2, 2, 3]);
  assert.equal(c.reduce((a, b) => a + b, 0), 11);
});

test("percentileRank", () => {
  const s = sortedCopy([5, 1, 3, 2, 4]);
  assert.equal(percentileRank(s, 0), 0);
  assert.equal(percentileRank(s, 3), 60);
  assert.equal(percentileRank(s, 3.5), 60);
  assert.equal(percentileRank(s, 5), 100);
  assert.ok(Number.isNaN(percentileRank(s, NaN)));
  assert.ok(Number.isNaN(percentileRank([], 1)));
});

test("scaleLinear and paths", () => {
  const s = scaleLinear(0, 10, 100, 200);
  assert.equal(s(5), 150);
  assert.equal(scaleLinear(3, 3, 0, 10)(3), 5);
  assert.equal(linePath([[0, 0], [1, 2.5]]), "M0.00 0.00 L1.00 2.50");
  const p = rocPath([0, 0, 1], [0, 1, 1], { x: 10, y: 10, w: 100, h: 100 });
  assert.equal(p, "M10.00 110.00 L10.00 10.00 L110.00 10.00");
});

test("esc and fmt", () => {
  assert.equal(esc('<a href="x">&'), "&lt;a href=&quot;x&quot;&gt;&amp;");
  assert.equal(fmt(0.123456), "0.123");
  assert.equal(fmt(1234.567), "1235");
  assert.equal(fmt(0), "0");
  assert.equal(fmt(Infinity), "Infinity");
});

test("sortByAbs", () => {
  assert.deepEqual(sortByAbs([{ value: 1 }, { value: -3 }, { value: 2 }]).map((i) => i.value), [-3, 2, 1]);
});

const wellFormed = (s) => {
  assert.ok(s.startsWith("<svg") && s.endsWith("</svg>"));
  assert.ok(!/NaN|undefined/.test(s), "NaN/undefined leaked into SVG");
  assert.equal((s.match(/<svg/g) || []).length, 1);
};

test("gauge moves with probability", () => {
  const a = gaugeSvg(0.1), b = gaugeSvg(0.9);
  wellFormed(a); wellFormed(b);
  assert.notEqual(a, b);
  assert.ok(a.includes("#2e7d52") && b.includes("#b33a24"));
  wellFormed(gaugeSvg(NaN));
});

test("histogram marker position follows the current value", () => {
  const classes = [
    { name: "Benign", color: "#2e7d52", values: [1, 2, 2, 3] },
    { name: "Malignant", color: "#b33a24", values: [5, 6, 7, 8] },
  ];
  const mk = (cur) => histogramSvg({ classes, current: cur, label: "f" });
  const re = /<line x1="([\d.]+)"[^>]*stroke-dasharray="4 3"/;
  const x = (s) => Number(s.match(re)[1]);
  const lo = mk(1), hi = mk(8);
  wellFormed(lo); wellFormed(hi);
  assert.ok(x(hi) > x(lo));
  assert.ok(!re.test(mk(NaN)));
  wellFormed(mk(NaN));
});

test("scatter highlights the current point", () => {
  const points = [{ x: 0, y: 0, cls: 0 }, { x: 1, y: 1, cls: 1 }];
  const base = { points, xLabel: "x", yLabel: "y", classColors: ["#111", "#222"] };
  const s = scatterSvg({ ...base, current: { x: 0.5, y: 0.5 } });
  wellFormed(s);
  assert.ok(s.includes('r="7"'));
  wellFormed(scatterSvg(base));
});

test("importance, roc, confusion, calibration render", () => {
  wellFormed(importanceBarsSvg({ items: [{ name: "a<b", value: 2 }, { name: "b", value: 1, err: 0.5 }] }));
  wellFormed(rocSvg({ fpr: [0, 0.1, 1], tpr: [0, 0.9, 1], auc: 0.99 }));
  wellFormed(confusionSvg({ confusion: [[350, 7], [8, 204]] }));
  wellFormed(calibrationSvg({ meanPred: [0.05, 0.5, 0.95], fracPos: [0.02, 0.5, 0.98] }));
  assert.ok(importanceBarsSvg({ items: [{ name: "a<b", value: 2 }] }).includes("a&lt;b"));
});
