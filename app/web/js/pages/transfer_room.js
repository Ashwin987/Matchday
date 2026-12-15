import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, chip, kitStyle, meta, n1, n3, numList, photoSlot, sg, tabs, verdictChip } from "../ui.js";
const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");   // DOM replaceChildren(null) would print "null"

// TRANSFER ROOM: two tabs. "Hidden gems (by performance)" (game cards, filters, sort; the card flips to the Analyst numbers) and
// "Bargains (value for money)" (waits for hand-entered market values; DESCRIPTIVE).
function card(r, M) {
  const col = M.clubs[String(r.team_id)];
  const wrap = h("div", { class: `flip dcard${analyst() ? " flipped" : ""}`, style: kitStyle(col) });
  const btn = (label) => h("button", { type: "button", class: "ghost small", "aria-pressed": String(analyst()), "aria-label": `${label}: ${r.player_name}`,
    onclick: () => { const on = wrap.classList.toggle("flipped"); wrap.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(on)));
      (on ? back : front).querySelector("button").focus(); } }, label);
  const front = h("article", { class: "face front", "aria-label": `${r.player_name}, ${r.team}`, "aria-hidden": String(analyst()) }, [
    h("div", { class: "row", style: "justify-content:space-between" }, [h("div", { class: "ovr", style: "font-size:44px" }, [r.ovr == null ? "–" : String(Math.round(r.ovr)), h("small", {}, "OVR")]),
      h("div", { style: "text-align:right" }, [h("div", { class: "display", style: "font-size:15px;letter-spacing:.06em" }, r.group), h("div", { class: "tiny muted" }, `#${r.rank_overall}`)])]),
    h("div", { style: "display:grid;place-items:center;margin:4px 0" }, photoSlot({ name: r.player_name, initials: r.initials, photo: r.photo, col, size: 76 })),
    h("h3", { style: "text-align:center;font-size:20px" }, r.player_name),
    h("div", { class: "row", style: "justify-content:center" }, [r.club_now && r.club_now !== r.team ? h("span", { class: "tag" }, r.club_now) : chip(r.team, r.team_id, col), h("span", { class: "tag" }, `age ${r.age}`)]),
    r.form_note ? h("p", { class: "tiny muted", style: "text-align:center" }, r.form_note) : null,
    h("p", { class: "small", style: "margin-top:8px" }, r.scout),
    h("p", { class: "small" }, ["Plays like: ", h("strong", {}, r.plays_like || "–")]),
    marketLine(r.market),
    r.price_note ? h("p", { class: "tiny muted" }, r.price_note) : null,
    h("div", { class: "row" }, r.risk.tags.map((t) => h("span", { class: `tag ${r.risk.flagged ? "risk" : "ok"}` }, t))),
    r.no_forecast ? h("p", { class: "tiny", style: "color:var(--orange);margin-top:6px" }, "⚑ no M0 forecast: own record pulled toward the position average") : null,
    h("div", { class: "row", style: "justify-content:space-between;margin-top:8px" }, [h("a", { href: `#/player/${r.player_id}`, class: "small" }, "Player card →"), btn("Numbers")])]);
  const back = h("article", { class: "face back", "aria-label": `${r.player_name}: analyst numbers`, "aria-hidden": String(!analyst()) }, [
    h("h3", {}, `${r.player_name} · numbers`),
    numList({ "hidden gem score (PAR/38)": `${sg(r.score_par38, 2)}${r.score_lo90 != null ? ` [${n1(r.score_lo90)}, ${n1(r.score_hi90)}]` : ""}`, "forecast value/90": n3(r.forecast_p90),
      basis: r.score_basis, "rank (overall / group)": `${r.rank_overall} / ${r.rank_in_group}`, minutes: Math.round(r.minutes), "turnovers pct": r.turnovers_pct == null ? "–" : Math.round(r.turnovers_pct),
      "unusualness pct": r.unusualness_pct == null ? "–" : Math.round(r.unusualness_pct), flags: (r.reliability_flags || []).join("; ") || "none",
      ...(r.played_900_next != null ? { "next season": r.played_900_next ? (r.top20_next ? "top 20% of position" : "not top 20%") : "under 900 min" } : {}) }),
    h("p", { class: "tiny muted", style: "margin-top:8px" }, r.market ? r.market.scout : "Value not available."),
    h("div", { style: "margin-top:8px;text-align:right" }, btn("Card"))]);
  wrap.append(...nn(h("div", { class: "flip-in" }, [front, back])));
  wrap.addEventListener("transitionend", () => { const on = wrap.classList.contains("flipped"); front.setAttribute("aria-hidden", String(on)); back.setAttribute("aria-hidden", String(!on)); });
  const obs = new MutationObserver(() => { const on = wrap.classList.contains("flipped"); front.setAttribute("aria-hidden", String(on)); back.setAttribute("aria-hidden", String(!on));
    front.inert = on; back.inert = !on; });
  obs.observe(wrap, { attributes: true, attributeFilter: ["class"] });
  front.inert = analyst(); back.inert = !analyst();
  return wrap;
}

// v3.2: values and wages always with their source and date ("Estimated value (FootballTransfers)", "Estimated wage (Salary Sport)");
// no value -> "Value not available" (never 0). The strings are built on the server (app/v3.py market()).
export function marketLine(mk) {
  if (!mk) return null;
  return h("div", { class: "small" }, [h("div", {}, mk.status === "entered" ? h("strong", {}, mk.value_text) : h("span", { class: "muted" }, mk.value_text || "Value not available")),
    mk.contract_text ? h("span", { class: `tag${mk.expiring ? " risk" : ""}` }, mk.contract_text) : null,
    mk.wage_text ? h("div", { class: "tiny muted" }, mk.wage_text) : null,
    mk.flag && mk.flag.excluded ? h("span", { class: "tag risk" }, mk.flag.club_per_notes ? `No 2026-27 minutes — source lists him at ${mk.flag.club_per_notes}` : "No 2026-27 minutes") : null]);
}

// v6: "Fits tactic" filter (best-slot fit score 60+ from /api/v6/lists; descriptive) and the pressure-performers line
const TACTICS6 = [["", "any"], ["HIGH_PRESS_433", "High press 4-3-3"], ["LOW_BLOCK_541", "Low block 5-4-1"], ["COUNTER_442", "Counter-attacking (style only)"]];
async function fitIndex(seasons) {
  const best = new Map();
  let meta6 = null;
  for (const s of seasons) {
    let L;
    try { L = await get(`/v6/lists?season=${encodeURIComponent(s)}`); } catch (e) { continue; }
    meta6 = meta6 || L;
    for (const [k, v] of Object.entries(L.rows)) {
      const pid = k.split(":")[0];
      if (best.has(pid) || !v.fit) continue;                          // the first season listed wins (most recent first)
      best.set(pid, v.fit);
    }
  }
  return { fits: (pid, t) => (!t ? true : (((best.get(String(pid)) || {})[t] || {}).fit ?? -1) >= (meta6 ? meta6.meta.fits_min : 60)), L: meta6 };
}
function tacticSelect(st, onChange) {
  return h("label", { class: "small" }, ["Fits tactic ", h("select", { "aria-label": "Fits tactic", "data-filter": "tactic", onchange: (e) => { st.tactic = e.target.value; onChange(); } },
    TACTICS6.map(([v, t]) => h("option", { value: v, selected: v === (st.tactic || "") }, t)))]);
}
function pressureLine(L) {
  if (!L || !L.pressure) return null;
  return h("section", { class: "panel", style: "margin-top:16px", "data-v6": "pressure-performers" }, [h("h2", { style: "margin-top:0" }, "Pressure performers"),
    ...(L.pressure.any_pass ? [h("p", { class: "small" }, ["Only measures that passed the pre-registered test and the proportional check (amendment 2, post-hoc). A player is listed when his whole 90% range for the extra proportional rise per SD of pressure is above the league's own rise. Descriptive. ",
      h("a", { href: "/models#m-v6-pressure" }, "The test →")]),
      ...(L.pressure.performers || []).map((m) => m.statement ? h("p", { class: "small", "data-measure": m.measure, "data-pressure": "none" }, [h("strong", {}, `${m.label}: `), m.statement])
        : h("details", { class: "drawer", "data-measure": m.measure }, [h("summary", {}, `${m.label}: ${m.n} players`),
        m.volume_note ? h("p", { class: "small callout" }, m.volume_note) : null,
        m.borderline ? h("p", { class: "small", "data-borderline": "1" }, m.borderline) : null,
        h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%" }, [h("thead", {}, h("tr", {}, ["Player", "Club", "Position", "Extra rise per SD (log scale)", "90% range"].map((x) => h("th", { style: "text-align:left" }, x)))),
          h("tbody", {}, m.rows.map((r) => h("tr", {}, [h("td", {}, h("a", { href: `/player/${r.player_id}/overview` }, r.name)), h("td", {}, r.team), h("td", {}, r.group),
            h("td", { class: "num" }, (r.slope >= 0 ? "+" : "") + r.slope.toFixed(3)), h("td", { class: "num" }, `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}`)])))])),
        m.n > m.rows.length ? h("p", { class: "tiny muted" }, `Top ${m.rows.length} of ${m.n} shown.`) : null].filter(Boolean)))]
      : [h("p", { class: "small", "data-pressure": "none" }, [L.pressure.statement, " ", h("a", { href: "/models#m-v6-pressure" }, "The test →")])])]);
}

// v3.3 (K2): age filter shared by bargains and hidden gems; state lives in the URL (?age_min=&age_max=)
const AGE_BUTTONS = [["All ages", "", ""], ["Under 25", "", "24"], ["25–30", "25", "30"], ["31+", "31", ""]];
function ageFilter(st, onChange) {
  const btns = AGE_BUTTONS.map(([t, lo, hi]) => h("button", { type: "button", class: "ghost small", "aria-pressed": String(st.age_min === lo && st.age_max === hi),
    onclick: () => { st.age_min = lo; st.age_max = hi; onChange(); } }, t));
  const inp = (label, k) => h("label", { class: "small" }, [label, h("input", { type: "number", min: "15", max: "45", inputmode: "numeric", value: st[k], style: "width:64px",
    "aria-label": label.trim(), onchange: (e) => { st[k] = e.target.value; onChange(); } })]);
  return h("div", { class: "row", role: "group", "aria-label": "Age filter" }, [...btns, inp(" Age from ", "age_min"), inp(" to ", "age_max")]);
}
const m1 = (v) => (v == null ? "–" : `£${(v / 1e6).toFixed(1)}m`);
// v5: link to the /models OVR card
const ovrHow = (o) => (o ? h("p", { class: "small" }, h("a", { href: o.href, "data-link": "ovr-how" }, o.text)) : null);
const ovrCell = (r) => h("td", { class: "num", title: r.ovr == null ? "" : `90% range ${Math.round(r.ovr_lo90)}–${Math.round(r.ovr_hi90)}` },
  r.ovr == null ? "–" : h("strong", {}, String(Math.round(r.ovr))));

function bargainRow(r, M) {
  return h("tr", {}, [h("td", { class: "num" }, String(r.rank)),
    h("th", { scope: "row" }, [h("a", { href: `/player/${r.player_id}` }, r.player_name), h("div", { class: "tiny muted" }, M.group_noun[r.group])]),
    h("td", {}, [h("div", {}, r.club_now), r.form_note ? h("div", { class: "tiny muted" }, r.form_note) : null]),
    h("td", { class: "num" }, r.age == null ? "–" : String(Math.round(r.age))),
    ovrCell(r),
    h("td", { "data-col": "contract" }, r.contract_known ? r.contract_until : h("span", { class: "muted" }, r.contract_until)),
    h("td", { class: "num" }, r.par38 == null ? "–" : r.par38.toFixed(1)),
    h("td", { class: "num" }, m1(r.fee_gbp)),
    h("td", { class: "num" }, r.wage_missing ? h("span", { class: "tag tiny" }, "wage not available") : m1(r.wage_gbp)),
    h("td", { class: "num" }, m1(r.total_gbp)),
    h("td", { class: "num" }, h("strong", {}, r.pts_per_10m == null ? "–" : r.pts_per_10m.toFixed(2))),
    h("td", {}, r.tier ? h("span", { class: `tag${r.tier === "Bargain" ? " ok" : r.tier === "Premium" ? " risk" : ""}` }, r.tier) : "–")]);
}

async function bargainsPanel(panel, M, params) {
  const st = { age_min: params.get("age_min") || "", age_max: params.get("age_max") || "", wages: params.get("wages"), contract: params.get("contract") || "all",
    sort: params.get("sort") || "", dir: params.get("dir") || "", tactic: params.get("tactic") || "" };
  const FI = await fitIndex(["2026-27", "2025-26"]);
  const body = h("div", { "aria-live": "polite" });
  const draw = async () => {
    const q = new URLSearchParams();
    if (st.age_min) q.set("age_min", st.age_min);
    if (st.age_max) q.set("age_max", st.age_max);
    if (st.wages === "0") q.set("wages", "0");
    if (st.contract && st.contract !== "all") q.set("contract", st.contract);
    const qu = new URLSearchParams(q);                                 // the sort lives in the URL only (client-side)
    if (st.sort) { qu.set("sort", st.sort); if (st.dir) qu.set("dir", st.dir); }
    if (st.tactic) qu.set("tactic", st.tactic);
    history.replaceState(null, "", `/bargains${qu.toString() ? `?${qu}` : ""}`);
    const B = await get(`/v3/bargains${q.toString() ? `?${q}` : ""}`);
    if (B.status !== "ready") {
      body.replaceChildren(...nn(h("div", { class: "callout", role: "status", style: "margin-top:12px" }, [h("strong", {}, B.message), h("p", { class: "small muted" }, analyst() ? B.detail : "Estimated values, contracts and wages have not been entered yet. Until then, players show \"Value not available\".")])));
      return;
    }
    const wages = h("label", { class: "small" }, [h("input", { type: "checkbox", checked: B.include_wages, onchange: (e) => { st.wages = e.target.checked ? null : "0"; draw(); } }), " Include wages"]);
    const contract = h("label", { class: "small" }, ["Contract ", h("select", { "aria-label": "Contract filter", "data-filter": "contract", onchange: (e) => { st.contract = e.target.value; draw(); } },
      (B.contract_filters || []).map((o) => h("option", { value: o.value, selected: o.value === (B.contract || "all") }, o.label)))]);
    const SORT = { ovr: (r) => r.ovr, age: (r) => r.age, contract: (r) => r.contract_sort, pts: (r) => r.pts_per_10m, rank: (r) => r.rank };
    let rows = B.rows.filter((r) => FI.fits(r.player_id, st.tactic));
    if (st.sort && SORT[st.sort]) {
      const f = SORT[st.sort], sgn = st.dir === "desc" ? -1 : 1;
      rows.sort((a, b) => { const x = f(a), y = f(b); if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1; return x < y ? -sgn : x > y ? sgn : 0; });
    }
    const sortTh = (t, k, num) => h("th", { scope: "col", class: num ? "num" : "", "aria-sort": st.sort === k ? (st.dir === "desc" ? "descending" : "ascending") : "none" },
      h("button", { type: "button", class: "linkish", "data-sort": k, onclick: () => { st.dir = st.sort === k && st.dir !== "desc" ? "desc" : "asc"; st.sort = k; draw(); } },
        `${t}${st.sort === k ? (st.dir === "desc" ? " ▼" : " ▲") : ""}`));
    const heads = [sortTh("#", "rank", true), h("th", { scope: "col" }, "Player"), h("th", { scope: "col" }, "Current club"), sortTh("Age", "age", true), sortTh("OVR", "ovr", true),
      sortTh("Contract until", "contract", false), ...["PAR/38", "Fee", "Wages a year", B.include_wages ? "Total cost" : "Cost (fee only)"].map((t) => h("th", { scope: "col", class: "num" }, t)),
      sortTh("Pts per £10m", "pts", true), h("th", { scope: "col" }, "Tier")];
    body.replaceChildren(...nn(
      h("div", { class: "controls" }, [ageFilter(st, draw), wages, contract, tacticSelect(st, draw)]),
      st.tactic && FI.L ? h("p", { class: "small", "data-filter": "tactic" }, `Fits tactic: ${FI.L.meta.fits_rule}; ${rows.length} players.`) : null,
      st.tactic && FI.L ? h("p", { class: "tiny muted", "data-gk-fit": "hidden" }, `Goalkeepers are left out of this filter. ${FI.L.meta.gk_fit_message}`) : null,
      ovrHow(B.ovr_how),
      h("p", { class: "small" }, [h("strong", {}, B.showing), ". ", B.basis]),
      h("p", { class: "small muted" }, `${B.coverage} Sources: ${B.sources.value}; ${B.sources.wage}.`),
      h("p", { class: "small muted" }, `${B.n_left_pl} players with no 2026-27 minutes are not listed (the source lists them at another club; this could be injury).`),
      h("p", { class: "small muted" }, B.young_note),
      analyst() ? h("p", { class: "tiny muted" }, `Tiers: ${Object.entries(B.tiers).map(([k, v]) => `${k} ${v}`).join(", ")}; EUR→GBP ${B.eur_to_gbp} (user setting, ${B.rate_date}). ${B.cost_rule_label || ""}`) : null,
      h("p", { class: "tiny muted" }, B.contract_note || ""),
      h("div", { class: "tw" }, h("table", { class: "btable" }, [h("thead", {}, h("tr", {}, heads)), h("tbody", {}, rows.map((r) => bargainRow(r, M)))])),
      analyst() && B.left_pl.length ? h("details", { class: "drawer" }, [h("summary", {}, `Not listed (${B.left_pl.length})`), h("ul", { class: "small" }, B.left_pl.map((x) => h("li", {}, `${x.name} (${x.club}): ${x.text}`)))]) : null));
  };
  panel.append(...nn(h("h2", { style: "margin-top:0" }, "Bargains (value for money)"), h("div", { class: "row", style: "gap:8px" }, [verdictChip("DESCRIPTIVE", "Description"), h("span", { class: "small muted" }, "Value for money from our forecast, estimated values (FootballTransfers) and estimated wages (Salary Sport); not validated.")]), body));
  await draw();
}

export async function render(el, _r, params) {
  const season = params.get("season") || "2025-26";
  const tab = location.pathname.startsWith("/bargains") || params.get("tab") === "bargains" ? "bargains" : "gems";
  const M = await meta();
  const panel = h("div", { id: "tabpanel", role: "tabpanel", "aria-labelledby": `tab-${tab}` });
  const tl = tabs([["gems", "Hidden gems (by performance)"], ["bargains", "Bargains (value for money)"]], tab, (t, kb) => {
    if (t === tab) return;
    history.pushState(null, "", t === "bargains" ? "/bargains" : `/transfer?season=${encodeURIComponent(season)}`); dispatchEvent(new PopStateEvent("popstate"));
    if (kb) setTimeout(() => { const b = document.getElementById(`tab-${t}`); if (b) b.focus(); }, 300);
  }, "Transfer Room lists");
  const inner = h("div", { class: "tabbody" });
  panel.append(...nn(inner));
  el.append(...nn(h("div", { class: "kicker" }, "Transfer Room"), h("h1", {}, tab === "bargains" ? "Bargains" : "Hidden gems"), tl, panel));
  if (tab === "bargains") await bargainsPanel(inner, M, params);
  else await gemsPanel(inner, season, params, M);
  try { el.append(...nn(pressureLine(await get(`/v6/lists?season=${encodeURIComponent(season)}`)))); } catch (e) { /* no v6 data */ }
}

async function gemsPanel(el, season, params, M) {
  const st = { group: params.get("group") || "", club: params.get("club") || "", sort: params.get("sort") || "score", age_min: params.get("age_min") || "", age_max: params.get("age_max") || "",
    tactic: params.get("tactic") || "" };
  const FI = await fitIndex([season]);
  const q0 = () => { const q = new URLSearchParams({ season }); if (st.age_min) q.set("age_min", st.age_min); if (st.age_max) q.set("age_max", st.age_max); return q; };
  let T = await get(`/v3/transfer?${q0()}`);
  el.append(...nn(h("h2", { style: "margin-top:0" }, T.title),
    T.list_note ? h("p", { class: "small", style: "color:var(--gold)" }, T.list_note) : null,
    ovrHow(T.ovr_how),
    h("div", { class: "callout", role: "note" }, [h("div", { class: "row" }, [verdictChip(T.banner_verdict, T.banner_verdict_plain), h("strong", {}, T.banner)]),
      analyst() ? h("p", { class: "tiny muted" }, `${T.banner_analyst.diamonds.top20}/${T.banner_analyst.diamonds.n_900_next} hidden gems vs ${T.banner_analyst.non_diamonds.top20}/${T.banner_analyst.non_diamonds.n_900_next} others in their position's top 20% next season; difference ${sg(T.banner_analyst.difference, 2)}, 95% [${sg(T.banner_analyst.ci95[0], 2)}, ${sg(T.banner_analyst.ci95[1], 2)}]`) : null]),
    h("p", { class: "small muted" }, analyst() ? `${T.rule} Score: ${T.score} ${T.k_note}. Big-six eligibility uses the CURRENT club (2026-27 rounds 1-10, else the estimated-value source).` : "Young players outside the big six (by their current club), ranked by what our forecast says they would be worth over a fringe player of their position."),
    T.signed.length ? h("p", { class: "small" }, ["Already signed by a big-six club, so no longer listed: ", ...T.signed.map((x, i) => h("span", {}, `${i ? "; " : ""}${x.player_name} (${x.text})`))]) : null));
  const clubs = [...new Set(T.rows.map((r) => r.club_now || r.team))].sort();
  const grid = h("div", { class: "dgrid", "aria-live": "polite" });
  const count = h("span", { class: "small muted" });
  const ageBox = h("div");
  const gkNote = h("div");
  const draw = async (refetch = false) => {
    if (refetch) T = await get(`/v3/transfer?${q0()}`);
    let rows = T.rows.filter((r) => (!st.group || r.group === st.group) && (!st.club || (r.club_now || r.team) === st.club) && FI.fits(r.player_id, st.tactic));
    const key = { score: (r) => -r.score_par38, age: (r) => r.age, ovr: (r) => -(r.ovr ?? -1), name: (r) => r.player_name }[st.sort];
    rows = rows.slice().sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0));
    grid.replaceChildren(...nn(...rows.map((r) => card(r, M))));
    count.textContent = `Showing ${rows.length} of ${T.n_all} hidden gems`;
    gkNote.replaceChildren(...nn(st.tactic && FI.L ? h("p", { class: "tiny muted", "data-gk-fit": "hidden" }, `Goalkeepers are left out of the "Fits tactic" filter. ${FI.L.meta.gk_fit_message}`) : null));
    ageBox.replaceChildren(...nn(ageFilter(st, () => draw(true))));
    history.replaceState(null, "", `/transfer?${new URLSearchParams({ season, ...Object.fromEntries(Object.entries(st).filter(([, v]) => v)) })}`);
  };
  const sel = (label, k, opts) => h("label", {}, [label, h("select", { onchange: (e) => { st[k] = e.target.value; draw(); } }, opts.map(([v, t]) => h("option", { value: v, selected: String(v) === String(st[k]) }, t)))]);
  el.append(...nn(h("div", { class: "controls", role: "group", "aria-label": "Filter and sort" }, [
    sel("Position", "group", [["", "all"], ...["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"].map((g) => [g, M.group_noun[g]])]),
    sel("Club", "club", [["", "all"], ...clubs.map((c) => [c, c])]),
    sel("Sort", "sort", [["score", "forecast value"], ["ovr", "OVR"], ["age", "youngest"], ["name", "name"]]),
    tacticSelect(st, () => draw()),
    h("label", {}, ["List", h("select", { onchange: (e) => { history.pushState(null, "", `/transfer?season=${encodeURIComponent(e.target.value)}`); dispatchEvent(new PopStateEvent("popstate")); } },
      T.seasons.map((x) => h("option", { value: x, selected: x === season }, x)))]), count]), ageBox, gkNote));
  el.append(...nn(grid));
  await draw();
}
