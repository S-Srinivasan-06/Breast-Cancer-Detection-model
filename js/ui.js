// Pure helpers for the demo UI (no DOM access): labels, formatting, plausibility
// warnings, occlusion contributions, and normalising model/*.json artifacts.
import { RAW_FEATURES, engineer } from "./features.js";
import { margin } from "./xgb.js";
import { extent, sortedCopy } from "./charts.js";

const GROUP_SUFFIX = { mean: "_mean", se: "_se", worst: "_worst" };
export const GROUPS = ["mean", "se", "worst"];

export function featuresInGroup(group) {
  return RAW_FEATURES.filter((f) => f.endsWith(GROUP_SUFFIX[group]));
}

const BASE_LABELS = {
  radius: "Radius", texture: "Texture", perimeter: "Perimeter", area: "Area",
  smoothness: "Smoothness", compactness: "Compactness", concavity: "Concavity",
  "concave points": "Concave points", symmetry: "Symmetry", fractal_dimension: "Fractal dimension",
};
const GROUP_LABELS = { mean: "mean", se: "standard error", worst: "worst" };

export function labelFor(name) {
  const m = /^(.*)_(mean|se|worst)$/.exec(name);
  if (!m) return name.replace(/_/g, " ");
  return `${BASE_LABELS[m[1]] || m[1]} (${GROUP_LABELS[m[2]]})`;
}

export function decimalsForStep(step) {
  if (!(step > 0)) return 3;
  return Math.min(8, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)));
}

// Nice slider step from a feature's range: about 1/500 of the span, rounded to 1/2/5 * 10^k.
export function niceStep(min, max) {
  const span = max - min;
  if (!(span > 0)) return 0.001;
  const raw = span / 500;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}

export function median(sorted) {
  const n = sorted.length;
  if (!n) return NaN;
  return n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

// rows: [{raw:[30], label}] -> {name: {min, max, median, step}}
export function featureRanges(rows) {
  const out = {};
  RAW_FEATURES.forEach((name, i) => {
    const col = rows.map((r) => r.raw[i]);
    const [min, max] = extent(col);
    out[name] = { min, max, median: median(sortedCopy(col)), step: niceStep(min, max) };
  });
  return out;
}

// Implausible-combination warnings for a raw feature vector (30 values).
// Thresholds come from the observed dataset: worst >= mean for every row, area and
// perimeter within about 25-30 percent of what the radius implies.
export function plausibilityWarnings(raw) {
  const idx = (n) => RAW_FEATURES.indexOf(n);
  const out = [];
  for (const base of ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave points", "symmetry", "fractal_dimension"]) {
    const mean = raw[idx(`${base}_mean`)], worst = raw[idx(`${base}_worst`)];
    if (worst < mean) out.push(`${BASE_LABELS[base]} (worst) is below ${BASE_LABELS[base].toLowerCase()} (mean); the worst value is the largest of the nuclei, so this does not occur in the dataset.`);
  }
  const r = raw[idx("radius_mean")], a = raw[idx("area_mean")], p = raw[idx("perimeter_mean")];
  if (r > 0) {
    const ar = a / (Math.PI * r * r), pr = p / (2 * Math.PI * r);
    if (ar < 0.75 || ar > 1.3) out.push("Mean area is inconsistent with mean radius (area is roughly pi times radius squared in the data).");
    if (pr < 0.9 || pr > 1.3) out.push("Mean perimeter is inconsistent with mean radius (perimeter is roughly 2 pi times radius in the data).");
  }
  return out;
}

// Occlusion: replace one raw feature at a time by the dataset median and report the
// margin change (current margin minus occluded margin), sorted by |delta|.
// Positive delta = that feature pushes toward malignant.
export function occlusionContributions(model, raw, medians) {
  const base = margin(model, engineer(raw));
  return RAW_FEATURES.map((name, i) => {
    const alt = raw.slice();
    alt[i] = medians[i];
    return { name, delta: base - margin(model, engineer(alt)) };
  }).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
}

// ---------- artifact normalisation ----------

// presets.json may be a list, {presets: [...]}, or a keyed object; return [{key, id, label, proba}].
export function normalizePresets(presets) {
  let entries;
  const p = presets && presets.presets ? presets.presets : presets;
  if (Array.isArray(p)) entries = p.map((e, i) => [e.kind || e.key || e.name || `preset${i}`, e]);
  else entries = Object.entries(p || {}).filter(([, e]) => e && typeof e === "object" && !Array.isArray(e) && (e.id !== undefined || e.row_id !== undefined));
  return entries.map(([key, e]) => ({
    key,
    id: Number(e.id !== undefined ? e.id : e.row_id),
    label: e.label !== undefined ? e.label : e.true_label !== undefined ? e.true_label : e.diagnosis,
    proba: e.proba !== undefined ? e.proba : e.proba_py,
  }));
}

export function labelName(l) {
  return l === 1 || l === "M" || l === "malignant" ? "malignant" : "benign";
}

export function pct(v, d = 1) {
  return Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : "n/a";
}

const METRIC_ORDER = ["accuracy", "roc_auc", "precision", "recall", "f1"];
const METRIC_NAMES = { accuracy: "Accuracy", roc_auc: "ROC-AUC", precision: "Precision", recall: "Recall", f1: "F1" };

// metrics.json -> {head: [...], rows: [[...]], mean: [...], std: [...]} for a per-fold table.
export function foldTable(metrics) {
  const cv = metrics.cv;
  const f = (v) => (Number.isFinite(v) ? v.toFixed(4) : "n/a");
  return {
    head: ["Fold", "n", ...METRIC_ORDER.map((m) => METRIC_NAMES[m])],
    rows: cv.folds.map((x) => [String(x.fold), String(x.n), ...METRIC_ORDER.map((m) => f(x[m]))]),
    mean: ["Mean", "", ...METRIC_ORDER.map((m) => f(cv.mean[m]))],
    std: ["Std", "", ...METRIC_ORDER.map((m) => f(cv.std[m]))],
  };
}

// importance kind: "gain" | "permutation" | "shap" -> [{name, value, err?}] top n
export function importanceItems(metrics, kind, n = 12) {
  const imp = metrics.importance;
  if (kind === "permutation") {
    return imp.permutation.slice(0, n).map((e) => ({ name: e.feature, value: e.mean, err: e.std }));
  }
  const src = kind === "shap" ? imp.shap_mean_abs : imp.gain;
  return src.slice(0, n).map((e) => ({ name: e.feature, value: e.value }));
}
