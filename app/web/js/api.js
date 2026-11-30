// Same-origin, read-only JSON API (the server binds to 127.0.0.1). No other host is ever contacted.
const cache = new Map();
export async function get(path) {
  if (cache.has(path)) return cache.get(path);
  const p = fetch(path, { headers: { Accept: "application/json" } }).then(async (r) => {
    if (!r.ok) { const t = await r.json().catch(() => ({})); throw new Error(t.detail || `${r.status} ${r.statusText}`); }
    return r.json();
  });
  cache.set(path, p);
  p.catch(() => cache.delete(path));
  return p;
}
export const VERDICTS = ["SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY", "DESCRIPTIVE", "PENDING"];
export function badge(v, h) { return h("span", { class: `badge v-${String(v).replace(/ /g, "-")}` }, v); }
