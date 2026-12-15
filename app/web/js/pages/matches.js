import { get } from "../api.js";
import { h, s, figure, lines, legend, pitchSvg, py, CAT, fmt, sgn } from "../svg.js";
import { ci } from "../chart_interact.js";

const TYPES = ["pass", "carry", "take_on", "shot", "cross", "tackle", "interception", "ball_recovery", "clearance", "foul", "other"];

export async function render(el, [mid], params) {
  el.append(h("h1", {}, "Matches"));
  const T = await get("/teams");
  const teams = T.teams.slice().sort((a, b) => a.team.localeCompare(b.team));
  const team = params.get("team") || String(teams.find((t) => t.team === "Man Utd")?.team_id || teams[0].team_id);
  const season = params.get("season") || "2026-27";
  const nav = (t, se) => (location.hash = `#/matches?team=${t}&season=${se}`);
  const tsel = h("select", { "aria-label": "Team", onchange: (e) => nav(e.target.value, season) }, teams.map((t) => h("option", { value: t.team_id, selected: String(t.team_id) === team }, t.team)));
  const ssel = h("select", { "aria-label": "Season", onchange: (e) => nav(team, e.target.value) }, ["2024-25", "2025-26", "2026-27"].map((x) => h("option", { value: x, selected: x === season }, x)));
  const M = await get(`/matches?team=${team}&season=${season}`);
  const msel = h("select", { "aria-label": "Match", onchange: (e) => (location.hash = `#/matches/${e.target.value}?team=${team}&season=${season}`) },
    [h("option", { value: "" }, "Choose a match…"), ...M.matches.map((m) => h("option", { value: m.match_id, selected: String(m.match_id) === mid },
      `${m.date}  ${m.home_team} ${m.home_score}-${m.away_score} ${m.away_team}`))]);
  el.append(h("div", { class: "controls" }, [tsel, ssel, msel]));
  const id = mid || (M.matches.length ? M.matches[M.matches.length - 1].match_id : null);
  if (!id) return;
  const D = await get(`/matches/${id}`);
  const m = D.match, A = D.actions, n = A.type.length;
  const teamName = { [m.home_team_id]: m.home_team, [m.away_team_id]: m.away_team };
  const tcol = { [m.home_team_id]: CAT[0], [m.away_team_id]: CAT[1] };
  el.append(h("h2", {}, `${m.home_team} ${m.home_score}-${m.away_score} ${m.away_team}`), h("p", { class: "small muted" }, `${m.date} · ${m.venue || ""} · ${D.notes.coordinates}`));
  // timelines
  const MS = `${m.home_team} ${m.home_score}-${m.away_score} ${m.away_team}, ${m.date} (${season}${season === "2026-27" ? ", rounds 1-10" : ""})`;   // v6.3: every chart states its sample
  const tl = D.timelines;
  const tser = (k) => tl.map((t) => ({ name: t.team, color: tcol[t.team_id], pts: t.t.map((x, i) => ({ x, y: t[k][i] })).filter((_, i) => i % 3 === 0 || i === t.t.length - 1) }));
  el.append(h("div", { class: "grid2" }, [
    h("section", { class: "card" }, figure("Cumulative possession value", "summed rating value (pv-v1.2) by match minute", "The steeper line is the team whose actions were adding more value at that point.", lines(tser("value"), { xfmt: (v) => `${v}'`, sub: MS, xname: "Minute" }), legend(tl.map((t) => [tcol[t.team_id], t.team])), { id: "match-cum-value", scope: MS })),
    h("section", { class: "card" }, figure("Cumulative xG", "expected goals (xg-v1.2) by match minute", "Each step is a shot; the height of the step is its xG.", lines(tser("xg"), { xfmt: (v) => `${v}'`, zero: true, sub: MS, xname: "Minute" }), legend(tl.map((t) => [tcol[t.team_id], t.team])), { id: "match-cum-xg", scope: MS }))]));
  // event pitch with filters
  const fTeam = h("select", { "aria-label": "Filter team" }, [h("option", { value: "" }, "Both teams"), ...[m.home_team_id, m.away_team_id].map((t) => h("option", { value: t }, teamName[t]))]);
  const fType = h("select", { "aria-label": "Filter action type" }, [h("option", { value: "" }, "All action types"), ...TYPES.map((t) => h("option", { value: t }, t.replace("_", " ")))]);
  const pl = Object.entries(D.players).sort((a, b) => a[1].localeCompare(b[1]));
  const fPl = h("select", { "aria-label": "Filter player" }, [h("option", { value: "" }, "All players"), ...pl.map(([k, v]) => h("option", { value: k }, v))]);
  const evHolder = h("div");
  const fMode = h("select", { "aria-label": "Events shown" }, [h("option", { value: "shots" }, "Shots + passes leading to a shot"),
    h("option", { value: "all" }, "Show all actions"), h("option", { value: "density" }, "Density of all actions")]);
  const drawEvents = () => {
    const svg = pitchSvg({ stripes: true }), g = s("g");
    const mode = fMode.value;
    let cnt = 0;
    const keep = (i) => (!fTeam.value || String(A.team_id[i]) === fTeam.value) && (!fPl.value || String(A.player_id[i]) === fPl.value);
    if (mode === "density") {
      const NX = 21, NY = 14, grid = new Array(NX * NY).fill(0);
      for (let i = 0; i < n; i++) {
        if (!keep(i)) continue;
        const ty = TYPES.includes(A.type[i]) ? A.type[i] : "other";
        if (fType.value && ty !== fType.value) continue;
        cnt++;
        grid[Math.min(NX - 1, Math.floor(A.x[i] / (105 / NX))) * NY + Math.min(NY - 1, Math.floor(A.y[i] / (68 / NY)))]++;
      }
      const mx = Math.max(1, ...grid);
      grid.forEach((v, j) => { if (!v) return; const ix = Math.floor(j / NY), iy = j % NY;
        g.append(s("rect", { x: ix * 105 / NX, y: py((iy + 1) * 68 / NY), width: 105 / NX, height: 68 / NY, fill: "var(--c1)", opacity: (0.1 + 0.85 * v / mx).toFixed(3),
          "data-ci": ci({ t: `Zone ${ix + 1} of ${NX} (length), ${iy + 1} of ${NY} (width)`, s: MS, r: [["Actions", String(v)]] }) })); });
    } else {
      for (let i = 0; i < n; i++) {
        if (!keep(i)) continue;
        const ty = TYPES.includes(A.type[i]) ? A.type[i] : "other";
        if (mode === "shots" && !(ty === "shot" || A.to_shot[i])) continue;
        if (mode === "all" && fType.value && ty !== fType.value) continue;
        cnt++;
        const c = tcol[A.team_id[i]], x = A.x[i], y = py(A.y[i]);
        const tip = ci({ t: D.players[A.player_id[i]] || teamName[A.team_id[i]], s: `${teamName[A.team_id[i]]}, ${MS}`,
          r: [["Minute", `${A.minute[i]}'`], ["Action", `${A.type[i].replace("_", " ")}${A.result[i] === "success" ? " (successful)" : A.result[i] === "fail" ? " (failed)" : ""}`],
            ["Value change", sgn(A.rating_value[i], 3)], A.xg[i] ? ["xG", fmt(A.xg[i], 2)] : null].filter(Boolean),
          href: A.player_id[i] != null && D.players[A.player_id[i]] ? `/player/${A.player_id[i]}?season=${season}` : null }), ser = teamName[A.team_id[i]];
        if ((A.to_shot[i] || ((ty === "pass" || ty === "carry" || ty === "cross") && fType.value)) && A.end_x[i] !== null)
          g.append(s("line", { x1: x, y1: y, x2: A.end_x[i], y2: py(A.end_y[i]), stroke: c, "stroke-width": A.to_shot[i] ? 0.45 : 0.25, opacity: A.result[i] === "fail" ? 0.35 : 0.75, "pointer-events": "none", "data-series": ser }));
        if (ty === "shot") g.append(s("circle", { cx: x, cy: y, r: 0.8 + 3 * Math.sqrt(A.xg[i] || 0), fill: A.result[i] === "success" ? c : "none", stroke: c, "stroke-width": 0.35, "data-ci": tip, "data-series": ser }));
        else g.append(s("circle", { cx: x, cy: y, r: 0.7, fill: A.result[i] === "fail" ? "none" : c, stroke: c, "stroke-width": 0.25, opacity: 0.8, "data-ci": tip, "data-series": ser }));
      }
    }
    svg.append(g);
    const cap = mode === "shots" ? "Shots (size = xG, filled = goal) and the pass or cross right before each shot, with its line. Switch to all actions or a density view."
      : mode === "all" ? "Filled = successful, hollow = failed. Choose an action type to see pass and carry lines." : "Darker = more actions in that zone (all actions of the filtered team/player).";
    evHolder.replaceChildren(figure("Events on the pitch", `${cnt} actions shown; metres, each team attacking left to right`, cap, svg,
      legend([[CAT[0], m.home_team], [CAT[1], m.away_team]]), { id: "match-events", scope: MS }));
  };
  [fTeam, fType, fPl, fMode].forEach((x) => x.addEventListener("change", drawEvents));
  drawEvents();
  el.append(h("section", { class: "card", style: "margin-top:16px" }, [h("div", { class: "controls" }, [fMode, fTeam, fType, fPl]), evHolder]));
  // replay
  const seqs = D.sequences.filter((q) => q.n >= 3).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const qsel = h("select", { "aria-label": "Possession" }, seqs.slice(0, 80).map((q) => h("option", { value: q.seq }, `${q.label}${q.shot ? " · shot" : ""}`)));
  const play = h("button", { type: "button", "aria-pressed": "false" }, "Play");
  const speed = h("select", { "aria-label": "Replay speed" }, [0.5, 1, 2, 4].map((v) => h("option", { value: v, selected: v === 1 }, `${v}×`)));
  const restart = h("button", { type: "button" }, "Restart");
  const info = h("div", { class: "small", "aria-live": "polite" });
  const rsvg = pitchSvg({ stripes: true }), trail = s("g"), ball = s("circle", { r: 1.1, fill: "var(--ink)", stroke: "var(--card)", "stroke-width": 0.3 });
  rsvg.append(trail, ball);
  let idx = [], k = 0, prog = 0, raf = null, last = 0, running = false;
  const load = (preview = true) => {     // v6.3: a chosen possession is drawn whole (every action has a tooltip); Play animates it from the start
    const q = +qsel.value; idx = []; for (let i = 0; i < n; i++) if (A.seq[i] === q) idx.push(i);
    k = 0; prog = 0; trail.replaceChildren(); stopAnim(); drawStep(0);
    if (preview && idx.length) { idx.forEach(commit); k = idx.length - 1; drawStep(1); done = true; }
  };
  let done = false;
  // coordinates run in each team's own attacking direction: mirror the other team into the possession team's frame
  const mir = (i) => idx.length && A.team_id[i] !== A.team_id[idx[0]];
  const X = (i, v) => (v === null ? null : mir(i) ? 105 - v : v), Y = (i, v) => (v === null ? null : mir(i) ? 68 - v : v);
  const pos = (i, f) => { const sx = X(i, A.x[i]), sy = py(Y(i, A.y[i])), ex = X(i, A.end_x[i]) ?? sx, ey = A.end_y[i] !== null ? py(Y(i, A.end_y[i])) : sy; return [sx + (ex - sx) * f, sy + (ey - sy) * f]; };
  function drawStep(f) {
    if (!idx.length) return;
    const i = idx[Math.min(k, idx.length - 1)];
    const [bx, by] = pos(i, f); ball.setAttribute("cx", bx); ball.setAttribute("cy", by);
    const cum = idx.slice(0, k + 1).reduce((a, j) => a + (A.rating_value[j] || 0), 0);
    info.textContent = `Action ${Math.min(k + 1, idx.length)}/${idx.length}: ${A.minute[i]}' ${D.players[A.player_id[i]] || ""} — ${A.type[i]} (${A.result[i]}), value change ${sgn(A.rating_value[i], 3)}; sequence total so far ${sgn(cum, 3)}`;
  }
  function commit(i) {
    const c = tcol[A.team_id[i]], [ex, ey] = pos(i, 1), v = A.rating_value[i] || 0;
    const [sx, sy] = pos(i, 0);
    trail.append(s("line", { x1: sx, y1: sy, x2: ex, y2: ey, stroke: c, "stroke-width": 0.45, opacity: 0.8, "stroke-dasharray": A.type[i] === "carry" ? "1 0.8" : null }));
    trail.append(s("circle", { cx: sx, cy: sy, r: 0.6 + Math.min(2.5, Math.abs(v) * 25), fill: v >= 0 ? "var(--over)" : "var(--under)", opacity: 0.55,
      "data-ci": ci({ t: D.players[A.player_id[i]] || teamName[A.team_id[i]], s: `${teamName[A.team_id[i]]}, ${MS}`, r: [["Minute", `${A.minute[i]}'`], ["Action", A.type[i].replace("_", " ")], ["Value change", sgn(v, 3)]] }) }));
  }
  function tick(ts) {
    const dt = last ? (ts - last) / 1000 : 0; last = ts;
    prog += dt * +speed.value * 1.4;
    while (prog >= 1 && k < idx.length) { commit(idx[k]); k++; prog -= 1; }
    if (k >= idx.length) { drawStep(1); k = idx.length - 1; stopAnim(); return; }
    drawStep(prog); raf = requestAnimationFrame(tick);
  }
  function stopAnim() { running = false; play.textContent = "Play"; play.setAttribute("aria-pressed", "false"); if (raf) cancelAnimationFrame(raf); raf = null; last = 0; }
  play.addEventListener("click", () => {
    if (running) { stopAnim(); return; }
    if (done || (k >= idx.length - 1 && prog === 0 && trail.childNodes.length)) { load(false); done = false; }
    running = true; play.textContent = "Pause"; play.setAttribute("aria-pressed", "true"); raf = requestAnimationFrame(tick);
  });
  restart.addEventListener("click", () => { load(false); done = false; }); qsel.addEventListener("change", () => load());
  el.append(h("section", { class: "card", style: "margin-top:16px" }, [
    h("h2", { style: "margin-top:0" }, "Replay a possession"),
    h("div", { class: "controls" }, [qsel, play, restart, h("label", {}, ["Speed ", speed])]),
    figure("Animated replay", "metres; circle size = size of the value change (blue = up, red = down)",
      `The ball follows each action in order. Each replay is ${D.notes.sequence}. Phase: ${D.notes.phase}.`, rsvg, null, { id: "match-replay", scope: MS }), info]));
  if (seqs.length) load();
  return () => stopAnim();
}
