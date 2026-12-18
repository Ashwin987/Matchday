import { get } from "../api.js";
import { h, legend } from "../svg.js";
import { ci } from "../chart_interact.js";
import { analyst, chip } from "../ui.js";
import { scoreBars, scoreContext } from "./shortlist.js";

// v6.7: the player page's "At another club" table. Each club row expands in place into "What <Player> would add to <Club>":
// value, how the club plays and uses his position, club role fit (style vs the club's current players in his role), key measures, cost, risks.
// One row open at a time; the open row is kept in the URL (?club=<id>) so it survives reload and can be shared.
// Every number and sentence comes from /api/v67/player/<id> (app/v67.py, built by app/build_data_v67.py) and /api/v33/club-values/<id>.
const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");
const sg = (x) => `${x >= 0.05 ? "+" : x <= -0.05 ? "−" : ""}${Math.abs(x).toFixed(1)}`;
const z2 = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;
const BAR_MIN = 55, BAR_MAX = 97;
const pct = (v) => (100 * (v - BAR_MIN)) / (BAR_MAX - BAR_MIN);

// ---------------------------------------------------------------------------------------------- blocks (also used by the ?for= section)
function block(title, kids, attrs = {}) {
  return h("div", { class: "whyblk", ...attrs }, nn(h("h3", {}, title), kids));
}
const ul = (lines) => h("ul", { class: "small" }, nn(lines).map((l) => h("li", {}, l)));

function shareBars(T, team) {
  return h("div", { "data-chart": "v67-tactic-shares", class: "sbars", role: "list", "aria-label": `${team}: share of league matches by tactic` }, T.shares.map((x) =>
    h("div", { class: "sbar", role: "listitem" }, [h("span", { class: "tiny sblab" }, x.label), h("span", { class: "pbar-wrap" }, [
      h("span", { class: "pbar ctx", "data-ci": ci({ t: `${team}: ${x.label}`, s: "2025-26 and 2026-27 (rounds 1-10) league matches", r: [["Share of matches", `${x.share}%`], ["Matches", String(x.matches)]] }) },
        h("i", { style: `width:${Math.max(2, x.share)}%` })), h("span", { class: "tiny pnum" }, `${x.share}%`)])])));
}

export function playBlock(X, A = analyst()) {
  const Pl = X.play;
  return block(`How ${X.team} play`, [ul([Pl.tactic.text, Pl.uses, Pl.cluster_text, Pl.tags_text]), shareBars(Pl.tactic, X.team)], { "data-v67": "play" });
}

function pairedBars(S, D, team) {
  const who = S.who;
  const rows = S.rows.map((r) => {
    const tipOf = (side) => ci({ t: r.label, s: `${D.name} vs ${who} (${team})`,
      r: [[`${D.name}`, `${r.his_bar} (z ${z2(r.his_z)})`], [cap(who), `${r.club_bar} (z ${z2(r.club_z)})`], ["Comparison", r.result_label]],
      note: side === "his" ? `He ${r.his_phrase}.` : `They ${r.club_phrase}.` });
    return h("div", { class: "pair", role: "listitem", "data-measure": r.measure, "data-result": r.result }, [
      h("span", { class: "tiny plab" }, r.label),
      h("span", { class: "ptrack" }, [h("i", { class: "avg", "aria-hidden": "true", style: `left:${pct(75)}%` }),
        h("span", { class: "pb his", "data-series": "his", "data-ci": tipOf("his"), style: `width:${Math.max(2, pct(r.his_bar))}%` }),
        h("span", { class: "pb club", "data-series": "club", "data-ci": tipOf("club"), style: `width:${Math.max(2, pct(r.club_bar))}%` })]),
      h("span", { class: `tiny tag pres ${r.result}` }, r.result_label),
      h("span", { class: "tiny muted pz" }, `${z2(r.his_z)} / ${z2(r.club_z)}`)]);
  });
  return h("div", { class: "pairs", "data-chart": "v67-role-bars", role: "list", "aria-label": `${D.name}'s style vs ${who}, measure by measure` }, rows);
}
const cap = (t) => (t ? t[0].toUpperCase() + t.slice(1) : t);

export function suitBlock(X, D, A = analyst()) {
  const S = X.suit;
  const kids = [];
  if (S.gk || !S.available) {
    kids.push(ul([S.text, X.tactic_fit && !S.gk ? X.tactic_fit.text : null]));
  } else {
    kids.push(h("p", { class: "small", style: "margin:0 0 4px" }, [h("span", { class: `tag fitv ${S.verdict === "Strong style match" ? "strong" : S.verdict === "Partial match" ? "partial" : "diff"}`, "data-fit": String(S.fit) },
      `${S.verdict} · fit ${S.fit}`), " ", A && S.lo90 != null ? h("span", { class: "tiny muted" }, `90% range ${S.lo90} to ${S.hi90}`) : null]));
    kids.push(ul([S.suits, S.different, X.tactic_fit ? X.tactic_fit.text : null, A && X.tactic_fit && X.tactic_fit.vs_replaced ? X.tactic_fit.vs_replaced : null]));
    if (A) {
      kids.push(legend([["var(--c1)", D.name, "his"], ["var(--c5)", cap(S.who), "club"]]), pairedBars(S, D, X.team),
        h("p", { class: "tiny muted" }, `${S.scale_note} Right: his z / their z.`),
        h("p", { class: "tiny muted" }, `Profile: ${S.players.map((p) => p.text).join(", ")}${S.profile_label ? ` (${S.profile_label})` : ""}. ${D.style_unit ? D.style_unit.text : ""}`),
        h("p", { class: "tiny muted" }, [`Score: ${S.formula}.`, `${S.range_rule}.`, `Bands: ${S.bands}`, `Comparison: ${S.rule}.`].join(" ")));
    } else {
      kids.push(h("p", { class: "tiny muted" }, `Compared with ${S.players.map((p) => p.name).join(", ")}${S.profile_label ? ` (${S.profile_label})` : ""}.`));
    }
  }
  if (S.divergence) kids.push(h("p", { class: "small callout", "data-v68": "divergence" }, S.divergence.text));   // v6.8: tactic fit vs club role fit
  kids.push(h("p", { class: "tiny muted", "data-v67-label": "1" }, S.label));
  return block("Would his style suit it?", kids, { "data-v67": "suit" });
}

function scoreLine(X, D, A) {
  if (X.score) {
    return h("div", { "data-v67": "score" }, nn(h("p", { class: "small", style: "margin:0" }, [h("strong", {}, X.score.text), " ", A ? null : scoreContext(X.score.context, A), " ",
      h("span", { class: "tiny muted" }, X.score.label)]), A ? scoreContext(X.score.context, A) : null,
      A ? scoreBars(X.score.components, { name: D.name, scope: `${X.team} · signing score` }, "v67-score") : null));
  }
  return h("p", { class: "small", "data-v67": "not-shortlisted" }, X.not_shortlisted.text);
}

function headline(X) {
  const items = [];
  if (X.adds && X.adds.points != null) items.push(["Points a season", sg(X.adds.points)]);
  if (X.suit && X.suit.available) items.push(["Club role fit", String(X.suit.fit)]);
  if (X.cost && X.cost.available) items.push(["Total cost", X.cost.total], ["Budget", X.cost.affordability_text.replace(/ \(.*\)$/, "")]);
  return h("div", { class: "row v67head", style: "gap:18px;flex-wrap:wrap", "data-v67": "headline" }, items.map(([k, v]) =>
    h("div", {}, [h("div", { class: "tiny muted" }, k), h("div", { class: "display", style: "font-size:20px" }, v)])));
}

export function panelBody(X, D, A = analyst()) {
  const links = h("p", { class: "small v67links" }, [h("a", { href: X.links.club.href, "data-club-link": "panel" }, X.links.club.text), " · ",
    h("a", { href: X.links.full.href, "data-full": "1" }, X.links.full.text)]);
  const parts = [h("h3", { class: "v67title", style: "margin:0 0 6px" }, X.title),
    X.row_status ? h("p", { class: "small" }, h("span", { class: "tag" }, X.row_status)) : null,
    h("p", { class: "summary", "data-v67": "summary" }, X.summary), scoreLine(X, D, A), headline(X)];
  if (!A) {
    parts.push(h("div", { class: "grid2 whygrid" }, [block(`How ${X.team} play`, ul([X.play.tactic.text, X.play.uses])), suitBlock(X, D, false)]), links);
    return parts;
  }
  const grid = [];
  const Ad = X.adds;
  grid.push(block("What he adds", ul(Ad.current ? [Ad.text, Ad.gap_text] : Ad.gap ? [Ad.text] :
    [Ad.text, `${Ad.role_text} ${Ad.takes_text}`, Ad.minutes_text, Ad.gap_text]), { "data-v67": "adds" }));
  grid.push(playBlock(X, A), suitBlock(X, D, A));
  if (X.improves) {
    const I = X.improves;
    grid.push(block("Where he improves them", [ul(I.text ? [I.text] : [...I.better.map((x) => `${x.text}.`), ...I.weaker.map((x) => `${x.text}.`)]),
      I.against ? h("p", { class: "tiny muted" }, `Compared with ${I.against}. ${I.note}`) : null], { "data-v67": "improves" }));
  }
  const C = X.cost;
  grid.push(block("Cost", ul(C.available ? [`Fee ${C.fee}; wages ${C.wages}; total ${C.total}.`, `Contract until ${C.contract}.`, C.per10m ? `${C.per10m}.` : null,
    `${cap(C.affordability_text)}. ${C.band}`, `Sources: ${C.source}.`] : [C.text]), { "data-v67": "cost" }));
  grid.push(block("Risks", ul(X.risks), { "data-v67": "risks" }));
  parts.push(h("div", { class: "grid2 whygrid" }, grid), links);
  return parts;
}

// ---------------------------------------------------------------------------------------------- the table
export async function clubPanels(el, P, M, params, onUrl) {
  const pid = P.player_id;
  const [C, D] = await Promise.all([get(`/v33/club-values/${pid}`), get(`/v67/player/${pid}`).catch(() => null)]);
  if (!C.rows.length) { el.append(h("p", { class: "muted" }, C.note)); return C; }
  const A = analyst();
  const ncol = 5 + (A ? 3 : 0);
  const open = { id: null };
  const rows = [];
  const tbody = h("tbody", {});
  const setOpen = (tid, scroll = false) => {
    for (const r of rows) {
      const on = r.tid === tid;
      r.btn.setAttribute("aria-expanded", String(on));
      r.tr.classList.toggle("open", on);
      r.pr.hidden = !on;
      if (on && !r.filled && D && D.panels[r.tid]) { r.cell.replaceChildren(h("div", { class: "v67body", role: "region", "aria-label": D.panels[r.tid].title }, nn(panelBody(D.panels[r.tid], D, A)))); r.filled = true; }
    }
    open.id = tid;
    onUrl(tid);
    if (scroll && tid) {                                                  // the table is attached after this function returns
      const r = rows.find((x) => x.tid === tid);
      let n = 0;
      const go = () => { if (r.tr.isConnected) r.tr.scrollIntoView({ block: "start" }); else if (n++ < 120) requestAnimationFrame(go); };
      if (r) requestAnimationFrame(go);
    }
  };
  for (const r of C.rows) {
    const tid = String(r.team_id);
    const btn = h("button", { type: "button", class: "rowbtn", "aria-expanded": "false", "aria-controls": `cvp-${tid}`, "data-club-btn": tid, disabled: D && D.panels[tid] ? null : true,
      "aria-label": `${r.team}: show what ${P.name} would add` }, [chip(r.team, r.team_id, M.clubs[tid], false), h("span", { class: "caret", "aria-hidden": "true" }, "▸")]);
    const tr = h("tr", { class: `cvrow ${r.is_current ? "current" : r.formation_gap ? "gap" : ""}`, "data-club": tid }, nn(
      h("th", { scope: "row" }, [btn, r.is_current ? h("span", { class: "tag ok tiny" }, "current club") : null]),
      h("td", { class: "num" }, r.points == null ? "–" : `${r.points >= 0 ? "+" : "−"}${Math.abs(r.points).toFixed(1)}`),
      h("td", {}, r.formation_gap ? `No ${C.noun} slot in their formation` : r.role),
      h("td", { class: "small" }, r.formation_gap || r.is_current ? "–" : r.displaces || "nobody (an open slot)"),
      A ? h("td", { class: "num" }, r.ppg == null ? "–" : r.ppg.toFixed(2)) : null,
      A ? h("td", { class: "num" }, r.lo90 == null ? "–" : `${r.lo90.toFixed(1)} to ${r.hi90.toFixed(1)}`) : null,
      A ? h("td", { class: "num" }, r.minutes == null ? "–" : Math.round(r.minutes).toLocaleString("en-GB")) : null,
      h("td", { class: "num" }, h("a", { href: `/club/${tid}`, class: "small", "data-club-link": "row" }, "Club page →"))));
    const cell = h("td", { colspan: String(ncol) });
    const pr = h("tr", { class: "cvpanel", id: `cvp-${tid}`, hidden: true, "data-panel": tid }, cell);
    const rec = { tid, btn, tr, pr, cell, filled: false };
    tr.addEventListener("click", (e) => {
      if (e.target.closest("a")) return;                                  // "Club page →" navigates; the rest of the row toggles
      if (btn.disabled) return;
      setOpen(open.id === tid ? null : tid);
    });
    rows.push(rec);
    tbody.append(tr, pr);
  }
  el.append(h("section", { class: "panel", "data-v67": "table" }, nn(h("h2", { style: "margin-top:0" }, "What he would add at each club"),
    h("p", { class: "small" }, `Extra league points a season at each club, best first. ${C.copy} Click a club to see what he would add there, how they play and whether his style would suit them.`),
    h("div", { class: "tw" }, h("table", { class: "cvt v67t" }, [h("thead", {}, h("tr", {}, nn(h("th", { scope: "col" }, "Club"), h("th", { scope: "col", class: "num" }, "Points a season"),
      h("th", { scope: "col" }, "Role"), h("th", { scope: "col" }, "Who he displaces"), A ? h("th", { scope: "col", class: "num" }, "Club points per goal") : null,
      A ? h("th", { scope: "col", class: "num" }, "90% range") : null, A ? h("th", { scope: "col", class: "num" }, "Minutes") : null,
      h("th", { scope: "col", class: "num", "aria-label": "Club page" }, "")))), tbody])),
    h("p", { class: "tiny muted" }, A ? `Source: ${C.source}. Unit: ${C.unit}. Description, not validated. Club role fit: ${D ? D.label : ""}` : "Description: model-derived, not yet validated as a forecast of points."))));
  const want = params.get("club");
  if (want && rows.some((r) => r.tid === want && !r.btn.disabled)) setOpen(want, true);
  return C;
}

// v6.7: the ?for= section gains the same "How <Club> play" and "Would his style suit it?" blocks
export async function forBlocks(P, forId) {
  let D;
  try { D = await get(`/v67/player/${P.player_id}`); } catch (e) { return null; }
  const X = D.panels[String(forId)];
  if (!X) return null;
  return h("section", { class: "panel why", "data-v67": "for", style: "margin-bottom:18px" }, [h("div", { class: "grid2 whygrid" }, [playBlock(X), suitBlock(X, D)])]);
}
