import { readFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
export const path = (...p) => join(ROOT, ...p);
export const have = (...p) => existsSync(path(...p));
export const readJson = (...p) => JSON.parse(readFileSync(path(...p), "utf8"));
export const readText = (...p) => readFileSync(path(...p), "utf8");
