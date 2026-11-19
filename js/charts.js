// Plain-SVG chart builders. Every function is pure: data in, SVG string out.
// No DOM, no chart library. Colours follow styles.css custom properties.

export const COLORS = {
  benign: "#2e7d52",
  malignant: "#b33a24",
  accent: "#5c4a3a",
  muted: "#6b6560",
  grid: "#e2d9ce",
  track: "#ece6df",
  ink: "#1a1a1a",
};

// ---------- numeric helpers (unit-tested) ----------

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function fmt(v, digits = 3) {
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(2);
  const intDigits = a >= 1 ? Math.floor(Math.log10(a)) + 1 : 0;
  return String(Number(v.toPrecision(Math.max(digits, intDigits))));
}

export function scaleLinear(d0, d1, r0, r1) {
  const span = d1 - d0;
  return (v) => (span === 0 ? (r0 + r1) / 2 : r0 + ((v - d0) / span) * (r1 - r0));
}

// Equal-width bin index of v in [min, max]; the max edge falls in the last bin.
// Returns -1 when v is outside the range or not finite.
export function binIndex(v, min, max, nBins) {
  if (!Number.isFinite(v) || v < min || v > max) return -1;
  if (max === min) return 0;
  return Math.min(nBins - 1, Math.floor(((v - min) / (max - min)) * nBins));
}

export function histogramBins(values, min, max, nBins) {
  const counts = new Array(nBins).fill(0);
  for (const v of values) {
    const i = binIndex(v, min, max, nBins);
    if (i >= 0) counts[i]++;
  }
  return counts;
}

// Percentage (0..100) of values <= v. `sorted` must be ascending.
export function percentileRank(sorted, v) {
  if (sorted.length === 0 || !Number.isFinite(v)) return NaN;
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= v) lo = mid + 1; else hi = mid;
  }
  return (lo / sorted.length) * 100;
}

export function sortedCopy(values) {
  return Float64Array.from(values).sort();
}

export function extent(values) {
  let min = Infinity, max = -Infinity;
  for (const v of values) { if (v < min) min = v; if (v > max) max = v; }
  return [min, max];
}

// Points [[x,y],...] -> SVG path "M x y L x y ...".
export function linePath(points) {
  return points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join(" ");
}

// ROC curve (fpr, tpr arrays in [0,1]) mapped into the plot box.
export function rocPath(fpr, tpr, box) {
  const sx = scaleLinear(0, 1, box.x, box.x + box.w);
  const sy = scaleLinear(0, 1, box.y + box.h, box.y);
  return linePath(fpr.map((f, i) => [sx(f), sy(tpr[i])]));
}

export function sortByAbs(items, key = "value") {
  return [...items].sort((a, b) => Math.abs(b[key]) - Math.abs(a[key]));
}

// ---------- SVG builders ----------

function svg(w, h, body, label) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}" font-family="Inter, system-ui, sans-serif" font-size="11">${body}</svg>`;
}

function text(x, y, s, extra = "") {
  return `<text x="${x}" y="${y}" fill="${COLORS.muted}" ${extra}>${esc(s)}</text>`;
}

function vtext(x, y, s) {
  return `<text transform="translate(${x} ${y}) rotate(-90)" text-anchor="middle" fill="${COLORS.muted}">${esc(s)}</text>`;
}

// Probability gauge: horizontal bar 0..1 with the 0.5 decision threshold.
export function gaugeSvg(proba, { width = 280, height = 56 } = {}) {
  const x0 = 8, x1 = width - 8, y = 22, bh = 12;
  const p = Math.min(1, Math.max(0, Number.isFinite(proba) ? proba : 0));
  const sx = scaleLinear(0, 1, x0, x1);
  const mid = sx(0.5), px = sx(p);
  const color = p >= 0.5 ? COLORS.malignant : COLORS.benign;
  const body =
    `<rect x="${x0}" y="${y}" width="${x1 - x0}" height="${bh}" rx="6" fill="${COLORS.track}"/>` +
    `<rect x="${x0}" y="${y}" width="${(px - x0).toFixed(2)}" height="${bh}" rx="6" fill="${color}"/>` +
    `<line x1="${mid}" x2="${mid}" y1="${y - 5}" y2="${y + bh + 5}" stroke="${COLORS.accent}" stroke-width="1.5"/>` +
    `<line x1="${px.toFixed(2)}" x2="${px.toFixed(2)}" y1="${y - 8}" y2="${y + bh + 8}" stroke="${color}" stroke-width="3"/>` +
    text(x0, y + bh + 22, "Benign 0") + text(x1, y + bh + 22, "1 Malignant", 'text-anchor="end"') +
    text(mid, y - 10, "threshold 0.5", 'text-anchor="middle"');
  return svg(width, height + 6, body, `Malignant probability ${(p * 100).toFixed(1)} percent`);
}

// Per-class histogram (share of each class) with the current value as a vertical line.
// classes: [{name, color, values: number[]}]
export function histogramSvg({ classes, current, label, nBins = 24, width = 520, height = 260 }) {
  const m = { l: 40, r: 12, t: 22, b: 36 };
  const pw = width - m.l - m.r, ph = height - m.t - m.b;
  const all = classes.flatMap((c) => Array.from(c.values));
  let [min, max] = extent(all);
  if (Number.isFinite(current)) { min = Math.min(min, current); max = Math.max(max, current); }
  if (!Number.isFinite(min)) { min = 0; max = 1; }
  const counts = classes.map((c) => histogramBins(c.values, min, max, nBins));
  const dens = counts.map((cs, k) => cs.map((n) => n / Math.max(1, classes[k].values.length)));
  const top = Math.max(1e-9, ...dens.flat());
  const sx = scaleLinear(min, max, m.l, m.l + pw);
  const sy = scaleLinear(0, top, m.t + ph, m.t);
  const bw = pw / nBins;
  let body = `<line x1="${m.l}" x2="${m.l + pw}" y1="${m.t + ph}" y2="${m.t + ph}" stroke="${COLORS.grid}"/>`;
  classes.forEach((c, k) => {
    dens[k].forEach((d, i) => {
      if (d <= 0) return;
      body += `<rect x="${(m.l + i * bw).toFixed(2)}" y="${sy(d).toFixed(2)}" width="${(bw - 0.5).toFixed(2)}" height="${(m.t + ph - sy(d)).toFixed(2)}" fill="${c.color}" fill-opacity="0.45"/>`;
    });
  });
  if (Number.isFinite(current)) {
    const x = sx(current);
    body += `<line x1="${x.toFixed(2)}" x2="${x.toFixed(2)}" y1="${m.t}" y2="${m.t + ph}" stroke="${COLORS.accent}" stroke-width="2" stroke-dasharray="4 3"/>`;
  }
  body += text(m.l, height - 18, fmt(min)) + text(m.l + pw, height - 18, fmt(max), 'text-anchor="end"');
  body += text(m.l + pw / 2, height - 5, label, 'text-anchor="middle"');
  body += vtext(11, m.t + ph / 2, "share of class");
  classes.forEach((c, k) => {
    const lx = m.l + k * 90;
    body += `<rect x="${lx}" y="4" width="10" height="10" fill="${c.color}" fill-opacity="0.6"/>` + text(lx + 14, 13, c.name);
  });
  return svg(width, height, body, `Distribution of ${label} by class`);
}

// Scatter of two features by class with the current sample highlighted.
// points: [{x, y, cls}] ; classColors: [color per cls index]
export function scatterSvg({ points, current, xLabel, yLabel, classColors, width = 520, height = 300 }) {
  const m = { l: 48, r: 12, t: 12, b: 38 };
  const pw = width - m.l - m.r, ph = height - m.t - m.b;
  let [x0, x1] = extent(points.map((p) => p.x));
  let [y0, y1] = extent(points.map((p) => p.y));
  if (current) {
    x0 = Math.min(x0, current.x); x1 = Math.max(x1, current.x);
    y0 = Math.min(y0, current.y); y1 = Math.max(y1, current.y);
  }
  const sx = scaleLinear(x0, x1, m.l, m.l + pw);
  const sy = scaleLinear(y0, y1, m.t + ph, m.t);
  let body = `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="none" stroke="${COLORS.grid}"/>`;
  for (const p of points) {
    body += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.6" fill="${classColors[p.cls]}" fill-opacity="0.5"/>`;
  }
  if (current) {
    const cx = sx(current.x).toFixed(1), cy = sy(current.y).toFixed(1);
    body += `<circle cx="${cx}" cy="${cy}" r="7" fill="none" stroke="${COLORS.accent}" stroke-width="2.5"/>` +
      `<circle cx="${cx}" cy="${cy}" r="2" fill="${COLORS.accent}"/>`;
  }
  body += text(m.l, height - 22, fmt(x0)) + text(m.l + pw, height - 22, fmt(x1), 'text-anchor="end"') +
    text(m.l + pw / 2, height - 6, xLabel, 'text-anchor="middle"') +
    text(m.l - 4, m.t + ph, fmt(y0), 'text-anchor="end"') + text(m.l - 4, m.t + 9, fmt(y1), 'text-anchor="end"') +
    vtext(11, m.t + ph / 2, yLabel);
  return svg(width, height, body, `${yLabel} against ${xLabel}`);
}

// Horizontal importance bars. items: [{name, value, err?}] (already ordered).
export function importanceBarsSvg({ items, width = 520, rowH = 22, color = COLORS.accent, highlight = [] }) {
  const m = { l: 150, r: 56, t: 6, b: 6 };
  const height = m.t + m.b + items.length * rowH;
  const maxV = Math.max(1e-12, ...items.map((i) => Math.abs(i.value) + (i.err || 0)));
  const sx = scaleLinear(0, maxV, 0, width - m.l - m.r);
  let body = "";
  items.forEach((it, i) => {
    const y = m.t + i * rowH;
    const w = Math.max(0, sx(Math.abs(it.value)));
    const hl = highlight.includes(it.name);
    body += text(m.l - 6, y + rowH / 2 + 4, it.name, 'text-anchor="end"') +
      `<rect x="${m.l}" y="${y + 3}" width="${w.toFixed(2)}" height="${rowH - 8}" fill="${color}" fill-opacity="${hl ? 0.95 : 0.7}"/>`;
    if (it.err) {
      const xe = m.l + sx(Math.abs(it.value) + it.err), xm = m.l + sx(Math.max(0, Math.abs(it.value) - it.err));
      body += `<line x1="${xm.toFixed(2)}" x2="${xe.toFixed(2)}" y1="${y + rowH / 2}" y2="${y + rowH / 2}" stroke="${COLORS.ink}" stroke-width="1"/>`;
    }
    body += text(m.l + w + 4, y + rowH / 2 + 4, fmt(it.value));
  });
  return svg(width, height, body, "Feature importance");
}

export function rocSvg({ fpr, tpr, auc, width = 320, height = 320 }) {
  const box = { x: 40, y: 12, w: width - 56, h: height - 56 };
  const body = `<rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" fill="none" stroke="${COLORS.grid}"/>` +
    `<line x1="${box.x}" y1="${box.y + box.h}" x2="${box.x + box.w}" y2="${box.y}" stroke="${COLORS.grid}" stroke-dasharray="4 3"/>` +
    `<path d="${rocPath(fpr, tpr, box)}" fill="none" stroke="${COLORS.accent}" stroke-width="2"/>` +
    text(box.x + box.w - 6, box.y + box.h - 10, `AUC ${Number(auc).toFixed(4)}`, 'text-anchor="end"') +
    text(box.x + box.w / 2, height - 8, "False positive rate", 'text-anchor="middle"') +
    vtext(12, box.y + box.h / 2, "True positive rate");
  return svg(width, height, body, `ROC curve, AUC ${Number(auc).toFixed(4)}`);
}

// confusion: [[tn, fp], [fn, tp]]
export function confusionSvg({ confusion, width = 280, height = 240 }) {
  const m = { l: 70, t: 28 }, cw = (width - m.l - 8) / 2, ch = (height - m.t - 30) / 2;
  const total = confusion.flat().reduce((a, b) => a + b, 0) || 1;
  const names = ["Benign", "Malignant"];
  let body = text(m.l + cw, 14, "Predicted", 'text-anchor="middle"');
  names.forEach((n, j) => { body += text(m.l + cw * (j + 0.5), m.t - 4, n, 'text-anchor="middle"'); });
  confusion.forEach((row, i) => {
    body += text(m.l - 6, m.t + ch * (i + 0.5) + 4, names[i], 'text-anchor="end"');
    row.forEach((v, j) => {
      const a = 0.12 + 0.7 * (v / total);
      body += `<rect x="${m.l + j * cw}" y="${m.t + i * ch}" width="${cw - 2}" height="${ch - 2}" fill="${i === j ? COLORS.benign : COLORS.malignant}" fill-opacity="${a.toFixed(2)}"/>` +
        `<text x="${m.l + cw * (j + 0.5)}" y="${m.t + ch * (i + 0.5) + 5}" text-anchor="middle" font-size="16" font-weight="600" fill="${COLORS.ink}">${v}</text>`;
    });
  });
  body += text(m.l + cw, height - 8, "Rows: actual class", 'text-anchor="middle"');
  return svg(width, height, body, "Confusion matrix");
}

export function calibrationSvg({ meanPred, fracPos, width = 320, height = 320 }) {
  const box = { x: 40, y: 12, w: width - 56, h: height - 56 };
  const sx = scaleLinear(0, 1, box.x, box.x + box.w), sy = scaleLinear(0, 1, box.y + box.h, box.y);
  const pts = meanPred.map((p, i) => [sx(p), sy(fracPos[i])]);
  const body = `<rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" fill="none" stroke="${COLORS.grid}"/>` +
    `<line x1="${box.x}" y1="${box.y + box.h}" x2="${box.x + box.w}" y2="${box.y}" stroke="${COLORS.grid}" stroke-dasharray="4 3"/>` +
    (pts.length ? `<path d="${linePath(pts)}" fill="none" stroke="${COLORS.accent}" stroke-width="1.5"/>` : "") +
    pts.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="${COLORS.accent}"/>`).join("") +
    text(box.x + box.w / 2, height - 8, "Mean predicted probability", 'text-anchor="middle"') +
    vtext(12, box.y + box.h / 2, "Fraction malignant");
  return svg(width, height, body, "Calibration curve");
}
