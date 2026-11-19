// Demo wiring: loads the real XGBoost trees (model/browser_model.json), builds the
// sliders, and re-renders the prediction and live charts on every input.
import { RAW_FEATURES, ENGINEERED_FEATURES, engineer } from "./js/features.js";
import { predictFeatures } from "./js/xgb.js";
import { parseDataCsv } from "./js/data.js";
import {
  COLORS, gaugeSvg, histogramSvg, scatterSvg, importanceBarsSvg, rocSvg, confusionSvg,
  calibrationSvg, percentileRank, sortedCopy, fmt,
} from "./js/charts.js";
import {
  GROUPS, featuresInGroup, labelFor, decimalsForStep, featureRanges, plausibilityWarnings,
  occlusionContributions, normalizePresets, labelName, pct, foldTable, importanceItems,
} from "./js/ui.js";

const $ = (id) => document.getElementById(id);

async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

const app = {
  model: null,
  rows: [],
  ranges: {},
  medians: [],
  values: new Array(RAW_FEATURES.length).fill(0), // current raw values (the single source of truth)
  source: null, // {id, label} while the sliders equal a real row
  presets: [],
  metrics: null,
  sorted: {}, // per feature, per class: sorted values
  dirty: false,
  inputs: {}, // name -> {range, num}
};

// ---------- sliders ----------

function fmtValue(name, v) {
  return Number(v).toFixed(decimalsForStep(app.ranges[name].step));
}

// Feature names such as "concave points_mean" contain spaces, which are not valid in
// element ids or CSS selectors, so ids are built from a slug.
const slug = (name) => name.replace(/[^A-Za-z0-9_-]/g, "_");

function buildSlider(name, container) {
  const r = app.ranges[name];
  const id = slug(name);
  const card = document.createElement("div");
  card.className = "slider-card";
  card.innerHTML = `
    <div class="slider-header">
      <label for="num-${id}">${labelFor(name)}</label>
      <input type="number" id="num-${id}" min="${r.min}" max="${r.max}" step="${r.step}">
    </div>
    <input type="range" id="sl-${id}" aria-label="${labelFor(name)}" min="${r.min}" max="${r.max}" step="${r.step}">
    <div class="slider-footer"><span>${fmt(r.min)}</span><span>${fmt(r.max)}</span></div>`;
  container.appendChild(card);
  const range = card.querySelector(`#sl-${id}`);
  const num = card.querySelector(`#num-${id}`);
  app.inputs[name] = { range, num };
  const idx = RAW_FEATURES.indexOf(name);
  const set = (v, from) => {
    if (!Number.isFinite(v)) return;
    app.values[idx] = v;
    if (from !== "range") range.value = v;
    if (from !== "num") num.value = fmtValue(name, v);
    app.source = null;
    schedule();
  };
  range.addEventListener("input", (e) => set(parseFloat(e.target.value), "range"));
  num.addEventListener("input", (e) => set(parseFloat(e.target.value), "num"));
}

function setAll(raw) {
  RAW_FEATURES.forEach((name, i) => {
    app.values[i] = raw[i];
    const { range, num } = app.inputs[name];
    range.value = raw[i];
    num.value = fmtValue(name, raw[i]);
  });
}

function loadRow(row) {
  setAll(row.raw);
  app.source = { id: row.id, label: row.label };
  render();
}

// ---------- rendering ----------

let pending = false;
function schedule() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; render(); });
}

function render() {
  if (!app.model) return;
  const feats = engineer(app.values);
  const out = predictFeatures(app.model, feats);
  const pM = out.proba;

  $("prob-malignant-text").textContent = pct(pM);
  $("prob-benign-text").textContent = pct(1 - pM);
  $("bar-malignant").style.width = `${(pM * 100).toFixed(1)}%`;
  $("bar-benign").style.width = `${((1 - pM) * 100).toFixed(1)}%`;
  const mal = out.label === 1;
  $("prediction-badge").textContent = mal ? "MALIGNANT" : "BENIGN";
  $("prediction-badge").className = `prediction-badge ${mal ? "is-malignant" : "is-benign"}`;
  $("result-card").className = `result-card ${mal ? "state-malignant" : "state-benign"}`;
  $("sample-source").textContent = app.source
    ? `Real dataset row id ${app.source.id}, true label ${labelName(app.source.label)}`
    : "Edited values (no longer a dataset row)";
  const g = gaugeSvg(pM);
  $("gauge").innerHTML = g;
  $("gauge-big").innerHTML = gaugeSvg(pM, { width: 320, height: 70 });

  const warn = plausibilityWarnings(app.values);
  const wEl = $("warnings");
  wEl.hidden = warn.length === 0;
  wEl.innerHTML = warn.length
    ? `<strong>Unusual combination</strong><ul>${warn.map((w) => `<li>${w}</li>`).join("")}</ul>`
    : "";

  $("engineered-list").innerHTML = ENGINEERED_FEATURES
    .map((n, i) => `<dt>${n.replace(/_/g, " ")}</dt><dd>${Number.isFinite(feats[30 + i]) ? fmt(feats[30 + i], 4) : String(feats[30 + i])}</dd>`)
    .join("");

  renderContrib();
  renderHistogram();
  renderScatter();
}

function renderContrib() {
  const top = occlusionContributions(app.model, app.values, app.medians).slice(0, 6);
  const maxAbs = Math.max(1e-9, ...top.map((t) => Math.abs(t.delta)));
  $("contrib").innerHTML = top.map((t) => {
    const w = (Math.abs(t.delta) / maxAbs) * 50;
    const side = t.delta >= 0 ? `left:50%;background:${COLORS.malignant}` : `right:50%;background:${COLORS.benign}`;
    return `<div class="contrib-row"><span class="contrib-name">${labelFor(t.name)}</span>
      <span class="contrib-track"><span class="contrib-mid"></span><span class="contrib-bar" style="width:${w.toFixed(1)}%;${side}"></span></span>
      <span class="contrib-val">${t.delta >= 0 ? "+" : ""}${t.delta.toFixed(2)}</span></div>`;
  }).join("");
}

function classSets(idx) {
  return [0, 1].map((c) => app.rows.filter((r) => r.label === c).map((r) => r.raw[idx]));
}

function renderHistogram() {
  const name = $("hist-feature").value;
  const idx = RAW_FEATURES.indexOf(name);
  const [ben, mal] = (app.sorted[name] ||= classSets(idx).map(sortedCopy));
  const cur = app.values[idx];
  $("hist-chart").innerHTML = histogramSvg({
    classes: [{ name: "Benign", color: COLORS.benign, values: ben }, { name: "Malignant", color: COLORS.malignant, values: mal }],
    current: cur, label: labelFor(name),
  });
  $("hist-caption").textContent =
    `Current value ${fmt(cur, 4)}: ${percentileRank(ben, cur).toFixed(0)}th percentile of benign rows, ` +
    `${percentileRank(mal, cur).toFixed(0)}th percentile of malignant rows.`;
}

function renderScatter() {
  const xi = RAW_FEATURES.indexOf($("sc-x").value), yi = RAW_FEATURES.indexOf($("sc-y").value);
  $("scatter-chart").innerHTML = scatterSvg({
    points: app.rows.map((r) => ({ x: r.raw[xi], y: r.raw[yi], cls: r.label })),
    current: { x: app.values[xi], y: app.values[yi] },
    xLabel: labelFor(RAW_FEATURES[xi]), yLabel: labelFor(RAW_FEATURES[yi]),
    classColors: [COLORS.benign, COLORS.malignant],
  });
}

// ---------- static panels from metrics.json ----------

function renderMetrics() {
  const m = app.metrics;
  if (!m) {
    $("metrics-table").innerHTML = `<p class="section-desc">Metrics file (model/metrics.json) could not be loaded.</p>`;
    return;
  }
  const t = foldTable(m);
  const tr = (cells, tag = "td", cls = "") => `<tr${cls ? ` class="${cls}"` : ""}>${cells.map((c) => `<${tag}>${c}</${tag}>`).join("")}</tr>`;
  $("metrics-table").innerHTML = `<table class="metrics-table"><thead>${tr(t.head, "th")}</thead><tbody>${t.rows.map((r) => tr(r)).join("")}${tr(t.mean, "td", "row-mean")}${tr(t.std, "td", "row-std")}</tbody></table>`;
  const extra = [];
  const p = m.cv && m.cv.pooled_oof;
  if (p && Number.isFinite(p.roc_auc)) extra.push(`Pooled out-of-fold ROC-AUC ${p.roc_auc.toFixed(4)}.`);
  const rc = m.repeated_cv;
  if (rc) extra.push(`Repeated CV (${rc.n_repeats} seeds): accuracy ${rc.accuracy_mean.toFixed(4)} ± ${rc.accuracy_std.toFixed(4)}, ROC-AUC ${rc.roc_auc_mean.toFixed(4)} ± ${rc.roc_auc_std.toFixed(4)}.`);
  extra.push("Per-fold values are shown as they are; fold 3 is the weakest. Mean and standard deviation are over the five folds.");
  $("metrics-extra").textContent = extra.join(" ");

  if (m.roc) $("roc-chart").innerHTML = rocSvg({ fpr: m.roc.fpr, tpr: m.roc.tpr, auc: m.roc.auc });
  if (p && p.confusion) $("cm-chart").innerHTML = confusionSvg({ confusion: p.confusion });
  if (m.calibration) $("cal-chart").innerHTML = calibrationSvg({ meanPred: m.calibration.bin_mean_pred, fracPos: m.calibration.bin_frac_pos });
  renderImportance();
}

function renderImportance() {
  if (!app.metrics || !app.metrics.importance) return;
  const kind = $("imp-kind").value;
  $("imp-chart").innerHTML = importanceBarsSvg({ items: importanceItems(app.metrics, kind, 12) });
  const desc = {
    gain: "Average loss reduction of splits on each feature in the booster refit on all 569 rows.",
    permutation: "Drop in the held-out score when a feature is shuffled; bars show the mean over folds with the standard deviation.",
    shap: "Mean absolute SHAP value over the dataset.",
  };
  $("imp-caption").textContent = `${desc[kind]} Top 12 of 35.`;
}

// ---------- boot ----------

function fillSelects() {
  const opts = RAW_FEATURES.map((n) => `<option value="${n}">${labelFor(n)}</option>`).join("");
  for (const id of ["hist-feature", "sc-x", "sc-y"]) $(id).innerHTML = opts;
  $("hist-feature").value = "radius_mean";
  $("sc-x").value = "radius_mean";
  $("sc-y").value = "concave points_mean";
  for (const id of ["hist-feature", "sc-x", "sc-y"]) $(id).addEventListener("change", () => { renderHistogram(); renderScatter(); });
  $("imp-kind").addEventListener("change", renderImportance);
}

function showError(msg) {
  const el = $("load-error");
  el.hidden = false;
  el.textContent = msg;
}

async function main() {
  fillSelects();
  let csv;
  try {
    [app.model, csv] = await Promise.all([
      getJson("model/browser_model.json"),
      fetch("data.csv").then((r) => { if (!r.ok) throw new Error(`data.csv: HTTP ${r.status}`); return r.text(); }),
    ]);
  } catch (e) {
    showError(`The model or dataset could not be loaded (${e.message}). Serve the folder over HTTP and reload; the demo cannot run without model/browser_model.json and data.csv.`);
    return;
  }
  app.rows = parseDataCsv(csv);
  app.ranges = featureRanges(app.rows);
  app.medians = RAW_FEATURES.map((n) => app.ranges[n].median);
  for (const g of GROUPS) featuresInGroup(g).forEach((n) => buildSlider(n, $(`sliders-${g}`)));

  const [presets, metrics] = await Promise.all([
    getJson("model/presets.json").catch(() => null),
    getJson("model/metrics.json").catch(() => null),
  ]);
  app.metrics = metrics;

  const byId = new Map(app.rows.map((r) => [r.id, r]));
  const names = { benign: "Clear benign row", malignant: "Clear malignant row", borderline: "Least certain row" };
  app.presets = presets ? normalizePresets(presets).filter((p) => byId.has(p.id)) : [];
  const bar = $("preset-bar");
  for (const p of app.presets) {
    const kind = Object.keys(names).find((k) => p.key.toLowerCase().includes(k.slice(0, 5)));
    const b = document.createElement("button");
    b.className = `preset-btn preset-${kind || "average"}`;
    b.textContent = `${names[kind] || p.key} (id ${p.id})`;
    b.addEventListener("click", () => loadRow(byId.get(p.id)));
    bar.appendChild(b);
  }
  if (!app.presets.length) bar.querySelector(".preset-hint").textContent = "Presets unavailable (model/presets.json missing); showing the first dataset row.";

  const start = (app.presets.find((p) => /malig/i.test(p.key)) || { id: app.rows[0].id }).id;
  loadRow(byId.get(start));
  renderMetrics();
}

main();
