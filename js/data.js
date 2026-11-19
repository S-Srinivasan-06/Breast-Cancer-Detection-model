// Parse data.csv (quoted header, trailing empty column) into rows.
import { RAW_FEATURES } from "./features.js";

function splitLine(line) {
  return line.split(",").map((c) => c.replace(/^"|"$/g, "").trim());
}

// Returns [{id, label (1 = M, 0 = B), raw: number[30] in RAW_FEATURES order}].
export function parseDataCsv(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== "");
  const header = splitLine(lines[0]);
  const col = Object.fromEntries(header.map((h, i) => [h, i]));
  for (const f of ["id", "diagnosis", ...RAW_FEATURES]) {
    if (!(f in col)) throw new Error(`data.csv missing column ${f}`);
  }
  return lines.slice(1).map((line) => {
    const c = splitLine(line);
    return {
      id: Number(c[col.id]),
      label: c[col.diagnosis] === "M" ? 1 : 0,
      raw: RAW_FEATURES.map((f) => Number(c[col[f]])),
    };
  });
}
