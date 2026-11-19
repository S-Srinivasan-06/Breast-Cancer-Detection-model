// Feature spec mirrored from the Python source of truth (features.py).
// RAW: the 30 data.csv measurement columns in file order.
// ENGINEERED: 5 derived columns. FEATURES = RAW + ENGINEERED (35).

const BASES = [
  "radius", "texture", "perimeter", "area", "smoothness",
  "compactness", "concavity", "concave points", "symmetry", "fractal_dimension",
];

export const RAW_FEATURES = [
  ...BASES.map((b) => `${b}_mean`),
  ...BASES.map((b) => `${b}_se`),
  ...BASES.map((b) => `${b}_worst`),
];

export const ENGINEERED_FEATURES = [
  "area_to_perimeter", "circularity", "radius_growth",
  "texture_variance", "concavity_density",
];

export const FEATURES = [...RAW_FEATURES, ...ENGINEERED_FEATURES];

const IDX = Object.fromEntries(RAW_FEATURES.map((n, i) => [n, i]));

// raw: array of 30 numbers in RAW_FEATURES order -> array of 35 numbers.
// Division follows IEEE 754 like numpy: x/0 = Infinity, 0/0 = NaN.
export function engineer(raw) {
  if (!raw || raw.length !== RAW_FEATURES.length) {
    throw new Error(`expected ${RAW_FEATURES.length} raw values`);
  }
  const g = (n) => raw[IDX[n]];
  const areaMean = g("area_mean");
  const radiusMean = g("radius_mean");
  return [
    ...raw,
    areaMean / g("perimeter_mean"),
    areaMean / (radiusMean * radiusMean),
    g("radius_worst") - radiusMean,
    g("texture_worst") - g("texture_mean"),
    g("concavity_mean") / g("concave points_mean"),
  ];
}
