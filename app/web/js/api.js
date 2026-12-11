// Same-origin, read-only JSON API under /api/ (the server binds to 127.0.0.1). No other host is ever contacted.
// v3.2: every JSON endpoint is under /api/; page paths always return the app (index.html).
export const apiPath = (path) => (path.startsWith("/api/") ? path : `/api${path.startsWith("/") ? "" : "/"}${path}`);
const cache = new Map();
// Static mode (the public site built by src/export_static.py): index.html carries <meta name="matchday-static">, and each /api URL
// (with its query) is read from its file in /api/ by ./static.js. Without the tag (the local app) nothing below changes.
export const STATIC = typeof document !== "undefined" && typeof document.querySelector === "function" &&
  document.querySelector('meta[name="matchday-static"]') !== null;
export async function get(path0) {
  const path = apiPath(path0);
  if (cache.has(path)) return cache.get(path);
  const p = STATIC ? import("./static.js").then((m) => m.staticGet(path)) : fetch(path, { headers: { Accept: "application/json" } }).then(async (r) => {
    if (!r.ok) { const t = await r.json().catch(() => ({})); throw new Error(t.detail || `${r.status} ${r.statusText}`); }
    const ct = r.headers.get("content-type") || "";
    if (!ct.includes("json")) throw new Error(`expected JSON from ${path}`);
    return r.json();
  });
  cache.set(path, p);
  p.catch(() => cache.delete(path));
  return p;
}
export const VERDICTS = ["SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY", "DESCRIPTIVE", "PENDING"];
export function badge(v, h) { return h("span", { class: `badge v-${String(v).replace(/ /g, "-")}` }, v); }
