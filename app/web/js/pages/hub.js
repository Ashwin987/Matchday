import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, chip, combobox, kitStyle, meta, num, numList, photoSlot, sectionTitle, verdictChip, n1, n3, sg, fold } from "../ui.js";

// HUB: transfer simulator, story cards, "most valuable to their club", Transfer Room and Clubs strips, RESULTS teaser.
function beatCard(b, i) {
  const A = analyst();
  const lvl = b.id === "level" ? b.analyst : null;
  const big = lvl ? h("div", { class: "big", "aria-hidden": "true" }, [num(lvl.par38, 1, ""), h("span", { class: "small muted", style: "font-family:var(--font-body);font-size:13px" }, " pts / season")]) : null;
  const flagged = b.id === "risk" && b.analyst && b.analyst.flagged;
  return h("article", { class: `beat${flagged ? " flagged" : ""}`, "aria-labelledby": `beat-${b.id}` }, [
    h("span", { class: "n", "aria-hidden": "true" }, String(i + 1)), h("h3", { id: `beat-${b.id}` }, b.title), big,
    h("p", {}, b.scout), b.flag ? h("span", { class: "tag risk" }, b.flag) : null,
    A && b.analyst ? numList(Object.fromEntries(Object.entries(b.analyst).filter(([k]) => !["thresholds", "note"].includes(k)))) : null,
    A && b.analyst && b.analyst.note ? h("p", { class: "tiny muted" }, b.analyst.note) : null]);
}

async function simulator(el, O) {
  const box = h("section", { class: "hero", "aria-labelledby": "sim-h" });
  const out = h("div", { "aria-live": "polite" });
  const def = O.players.find((p) => p.player_id === 123761) || O.players[0];
  let player = def, club = (O.clubs.find((c) => c.team === "Arsenal") || O.clubs[0]).team_id;
  const run = async () => {
    try {
      const S = await get(`/v3/simulate?player=${player.player_id}&club=${club}`);
      const col = (await meta()).clubs[String(S.club_id)];
      out.replaceChildren(
        h("div", { class: "row", style: "margin-top:14px" }, [photoSlot({ name: S.name, initials: S.initials, photo: S.photo, col: (await meta()).clubs[String(S.team_id)], size: 48 }),
          h("div", {}, [h("strong", { class: "display", style: "font-size:20px" }, S.name), h("div", { class: "small muted" }, `now ${S.team} · ${S.group}`)]),
          h("span", { class: "gold display", style: "font-size:22px" }, "→"), chip(S.club, S.club_id, col)]),
        h("div", { class: "beats" }, S.beats.map(beatCard)),
        h("p", { class: "row small", style: "margin-top:12px" }, [h("a", { href: `#/player/${S.player_id}` }, `Open ${S.name}'s card →`),
          h("a", { href: `#/club/${S.club_id}` }, `Open ${S.club} →`), h("a", { href: `#/player/${S.player_id}/another` }, "All 20 clubs →")]));
    } catch (e) { out.replaceChildren(h("p", { class: "err" }, e.message)); }
  };
  const pick = combobox({ label: "Player (2025-26, 900+ minutes)", items: O.players, value: def, placeholder: "Type a player",
    describe: (x) => `${x.team} · ${x.group}${x.forecast ? "" : " · no forecast"}`, onPick: (x) => { player = x; run(); } });
  const cs = h("select", { id: "sim-club", onchange: (e) => { club = +e.target.value; run(); } },
    O.clubs.map((c) => h("option", { value: c.team_id, selected: c.team_id === club }, c.team)));
  box.append(h("div", { class: "kicker" }, "Transfer simulator"), h("h1", { id: "sim-h" }, "What if he moved?"),
    h("p", { class: "muted" }, "Pick any player and any club: three things our data can say about the move."),
    h("div", { class: "sim-pick" }, [pick, h("span", { class: "arrow", "aria-hidden": "true" }, "→"),
      h("div", { class: "field" }, [h("label", { for: "sim-club" }, h("span", {}, "Club")), cs])]),
    analyst() ? h("p", { class: "tiny muted" }, `Rules: ${O.rule.par38}. Mismatch words: < ${O.rule.mismatch_words.close_below} close, >= ${O.rule.mismatch_words.very_different_from} very different (${O.rule.mismatch_words.basis}). Displacement band ±${O.rule.displacement_band}.`) : "",
    out);
  el.append(box);
  await run();
}

function leaders(L, M) {
  const A = analyst();
  return h("ol", { class: "leaders" }, L.map((r) => h("li", {}, [
    h("span", { class: "rk" }, String(r.rank)), photoSlot({ name: r.name, initials: r.initials, photo: r.photo, col: M.clubs[String(r.team_id)], size: 36 }),
    h("div", { class: "who" }, [h("a", { href: `#/player/${r.player_id}` }, r.name), h("div", { class: "row tiny muted", style: "gap:6px" },
      [chip(r.team, r.team_id, M.clubs[String(r.team_id)]), M.group_noun[r.group]])]),
    h("div", { class: "val" }, [num(r.PAR, 1), h("div", { class: "tiny muted" }, A ? `PAR v2 [${n1(r.PAR_lo)}, ${n1(r.PAR_hi)}] · ${Math.round(r.minutes)} min` : "points")])])));
}

export async function render(el) {
  const [H, O, M] = await Promise.all([get("/v3/hub"), get("/v3/sim-options"), meta()]);
  O.players.forEach((p) => { p.key = p.key || fold(p.name); });
  await simulator(el, O);
  // story cards
  el.append(sectionTitle("Stories", "Start here"), h("div", { class: "grid3" }, H.stories.map((s) => h("a", { class: "story", href: s.href }, [
    h("div", { class: "kicker" }, { turnovers: "Risk vs reward", departure: "Club dependency", bargain: "Transfer Room" }[s.id]), h("h3", {}, s.title),
    h("p", { class: "muted" }, s.scout), analyst() ? h("p", { class: "tiny muted" }, s.analyst.rule) : null, h("span", { class: "go" }, "Open →")]))));
  // leaderboard + transfer strip
  const lb = h("section", {}, [sectionTitle(`PAR ${H.par_version}, ${H.season}`, "Most valuable to their club"),
    h("p", { class: "small muted" }, analyst() ? "Points above replacement (PAR v2): league points over a fringe player of the same position in the same minutes; 90% interval in brackets."
      : "League points each player was worth to his club over a fringe player of his position."), leaders(H.leaders, M)]);
  const tr = h("section", {}, [sectionTitle("Transfer Room", "Diamonds", h("a", { href: "#/transfer", class: "small" }, "All diamonds →")),
    h("div", { class: "mini-cards", style: "grid-template-columns:1fr" }, H.diamonds.map((d) => h("a", { class: "story", href: `#/player/${d.player_id}`, style: `min-height:0;${kitStyle(M.clubs[String(d.team_id)])}` }, [
      h("div", { class: "row" }, [photoSlot({ name: d.player_name, initials: d.initials, photo: d.photo, col: M.clubs[String(d.team_id)], size: 44 }),
        h("div", {}, [h("strong", { class: "display", style: "font-size:18px" }, d.player_name), h("div", { class: "tiny muted" }, `${d.team} · ${d.noun} · age ${d.age}`)]),
        h("span", { class: "ovr", style: "font-size:34px;margin-left:auto" }, d.ovr == null ? "–" : String(Math.round(d.ovr)))]),
      h("p", { class: "small" }, d.scout), h("div", { class: "row" }, d.risk.tags.map((t) => h("span", { class: `tag ${d.risk.flagged ? "risk" : "ok"}` }, t)))]))) ]);
  el.append(h("div", { class: "grid2", style: "align-items:start" }, [lb, tr]));
  // clubs strip
  el.append(sectionTitle(`Clubs, ${H.season}`, "Twenty clubs in a phrase", h("a", { href: "#/clubs", class: "small" }, "All clubs →")),
    h("div", { class: "tiles" }, H.clubs.map((c) => h("a", { class: "tile", href: `#/club/${c.team_id}`, style: kitStyle(M.clubs[String(c.team_id)]) }, [
      h("div", { class: "band", "aria-hidden": "true" }), h("div", { class: "in" }, [h("strong", {}, c.team), h("div", { class: "small muted" }, c.style),
        h("div", { class: "small", style: "margin-top:4px" }, ["Most valuable: ", h("span", { class: "gold" }, c.mvp || "–"), analyst() && c.mvp_par != null ? ` (PAR ${sg(c.mvp_par)})` : ""])])]))));
  // results teaser (collapsed)
  el.append(h("details", { class: "teaser" }, [h("summary", {}, `What we found: ${H.results.length} findings`),
    h("ul", { class: "findings" }, H.results.map((f) => h("li", {}, [verdictChip(f.verdict, f.verdict_plain), h("span", {}, f.scout)]))),
    h("p", { class: "small" }, h("a", { href: "#/results" }, "All results, with why they matter →"))]));
}
