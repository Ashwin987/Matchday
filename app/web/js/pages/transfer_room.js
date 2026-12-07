import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, chip, kitStyle, meta, n1, n3, numList, photoSlot, sg, tabs, verdictChip } from "../ui.js";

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
    h("div", { class: "row", style: "justify-content:center" }, [chip(r.team, r.team_id, col), h("span", { class: "tag" }, `age ${r.age}`)]),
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
  wrap.append(h("div", { class: "flip-in" }, [front, back]));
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
    mk.flag && mk.flag.excluded ? h("span", { class: "tag risk" }, "Left the Premier League") : null]);
}

function bargainCard(r, M) {
  const col = M.clubs[String(r.team_id)];
  return h("article", { class: "panel", style: kitStyle(col), "aria-label": `${r.player_name}, ${r.team}` }, [
    h("div", { class: "row", style: "justify-content:space-between" }, [h("strong", { class: "display", style: "font-size:18px" }, r.player_name), r.tier ? h("span", { class: `tag${r.tier === "Bargain" ? " ok" : r.tier === "Premium" ? " risk" : ""}` }, r.tier) : null]),
    h("div", { class: "row tiny muted" }, [chip(r.team, r.team_id, col), ...[M.group_noun[r.group], r.age != null ? `age ${r.age}` : null,
      r.club_now && r.club_now !== r.team ? `2025-26 club; now at ${r.club_now}` : null].filter(Boolean).map((x) => h("span", {}, x))]),
    marketLine(r.market), h("p", { class: "small" }, r.scout),
    analyst() ? numList({ "forecast PAR/38": r.par38, "value for money (PAR/38 per £10m)": r.value_for_money, tier: r.tier || "–" }) : null,
    h("a", { href: `#/player/${r.player_id}`, class: "small" }, "Player card →")]);
}

async function bargainsPanel(panel, M) {
  const B = await get("/v3/bargains");
  panel.append(h("h2", { style: "margin-top:0" }, B.title), h("div", { class: "row", style: "gap:8px" }, [verdictChip(B.verdict, B.verdict_plain), h("span", { class: "small muted" }, B.label)]));
  if (B.status !== "ready") {
    panel.append(h("div", { class: "callout", role: "status", style: "margin-top:12px" }, [h("strong", {}, B.message), h("p", { class: "small muted" }, analyst() ? B.detail : "Estimated values, contracts and wages have not been entered yet. Until then, players show \"Value not available\".")]));
    return;
  }
  panel.append(h("p", { class: "small" }, `Value for money: forecast league points a season for every £10m of estimated value. Sources: ${B.sources.value}; ${B.sources.wage}.`),
    h("p", { class: "small muted" }, B.young_note),
    h("p", { class: "small muted" }, `${B.n_no_value} of ${B.n_pool} players in the forecast pool have no estimated value, so they cannot be ranked here. `
      + `${B.n_left_pl} players who have left the Premier League are not listed (their cards keep the flag).`),
    ...(analyst() ? [h("p", { class: "tiny muted" }, `Tiers: ${Object.entries(B.tiers).map(([k, v]) => `${k} ${v}`).join(", ")}; EUR→GBP ${B.eur_to_gbp} (user setting, ${B.rate_date}).`)] : []),
    h("div", { class: "dgrid" }, B.rows.map((r) => bargainCard(r, M))));
}

export async function render(el, _r, params) {
  const season = params.get("season") || "2025-26";
  const tab = params.get("tab") === "bargains" ? "bargains" : "gems";
  const M = await meta();
  const panel = h("div", { id: "tabpanel", role: "tabpanel", "aria-labelledby": `tab-${tab}` });
  const tl = tabs([["gems", "Hidden gems (by performance)"], ["bargains", "Bargains (value for money)"]], tab, (t, kb) => {
    if (t === tab) return;
    location.hash = t === "bargains" ? "#/transfer?tab=bargains" : `#/transfer?season=${encodeURIComponent(season)}`;
    if (kb) setTimeout(() => { const b = document.getElementById(`tab-${t}`); if (b) b.focus(); }, 300);
  }, "Transfer Room lists");
  const inner = h("div", { class: "tabbody" });
  panel.append(inner);
  el.append(h("div", { class: "kicker" }, "Transfer Room"), h("h1", {}, tab === "bargains" ? "Bargains" : "Hidden gems"), tl, panel);
  if (tab === "bargains") { await bargainsPanel(inner, M); return; }
  await gemsPanel(inner, season, params, M);
}

async function gemsPanel(el, season, params, M) {
  const T = await get(`/v3/transfer?season=${encodeURIComponent(season)}`);
  const st = { group: params.get("group") || "", age: params.get("age") || "", club: params.get("club") || "", sort: params.get("sort") || "score" };
  el.append(h("h2", { style: "margin-top:0" }, T.title),
    T.list_note ? h("p", { class: "small", style: "color:var(--gold)" }, T.list_note) : null,
    h("div", { class: "callout", role: "note" }, [h("div", { class: "row" }, [verdictChip(T.banner_verdict, T.banner_verdict_plain), h("strong", {}, T.banner)]),
      analyst() ? h("p", { class: "tiny muted" }, `${T.banner_analyst.diamonds.top20}/${T.banner_analyst.diamonds.n_900_next} hidden gems vs ${T.banner_analyst.non_diamonds.top20}/${T.banner_analyst.non_diamonds.n_900_next} others in their position's top 20% next season; difference ${sg(T.banner_analyst.difference, 2)}, 95% [${sg(T.banner_analyst.ci95[0], 2)}, ${sg(T.banner_analyst.ci95[1], 2)}]`) : null]),
    h("p", { class: "small muted" }, analyst() ? `${T.rule} Score: ${T.score} ${T.k_note}.` : "Young players outside the big six, ranked by what our forecast says they would be worth over a fringe player of their position."));
  const ages = [...new Set(T.rows.map((r) => r.age))].sort((a, b) => a - b);
  const clubs = [...new Set(T.rows.map((r) => r.team))].sort();
  const grid = h("div", { class: "dgrid", "aria-live": "polite" });
  const count = h("span", { class: "small muted" });
  const draw = () => {
    let rows = T.rows.filter((r) => (!st.group || r.group === st.group) && (!st.age || r.age <= +st.age) && (!st.club || r.team === st.club));
    const key = { score: (r) => -r.score_par38, age: (r) => r.age, ovr: (r) => -(r.ovr ?? -1), name: (r) => r.player_name }[st.sort];
    rows = rows.slice().sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0));
    grid.replaceChildren(...rows.map((r) => card(r, M)));
    count.textContent = `${rows.length} of ${T.rows.length} hidden gems`;
    history.replaceState(null, "", `#/transfer?${new URLSearchParams({ season, ...Object.fromEntries(Object.entries(st).filter(([, v]) => v)) })}`);
  };
  const sel = (label, k, opts) => h("label", {}, [label, h("select", { onchange: (e) => { st[k] = e.target.value; draw(); } }, opts.map(([v, t]) => h("option", { value: v, selected: String(v) === String(st[k]) }, t)))]);
  el.append(h("div", { class: "controls", role: "group", "aria-label": "Filter and sort" }, [
    sel("Position", "group", [["", "all"], ...["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"].map((g) => [g, M.group_noun[g]])]),
    sel("Age up to", "age", [["", "any"], ...ages.map((a) => [a, String(a)])]),
    sel("Club", "club", [["", "all"], ...clubs.map((c) => [c, c])]),
    sel("Sort", "sort", [["score", "forecast value"], ["ovr", "OVR"], ["age", "youngest"], ["name", "name"]]),
    h("label", {}, ["List", h("select", { onchange: (e) => { location.hash = `#/transfer?season=${encodeURIComponent(e.target.value)}`; } },
      T.seasons.map((x) => h("option", { value: x, selected: x === season }, x)))]), count]));
  el.append(grid);
  draw();
}
