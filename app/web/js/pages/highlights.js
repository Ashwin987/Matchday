import { get, STATIC } from "../api.js";
import { h, s, figure, pitchSvg, py, fmt, sgn, CAT } from "../svg.js";

// Animated SVG replay of a player's top 10 actions, each with its full possession (phases v1.5).
export async function renderHighlights(el, pid, season, option, pen = false, base = null) {
  // public static site: event-level clips are not published (the local app shows them)
  if (STATIC) { el.append(h("p", { class: "muted", "data-highlights": "local-only" }, "Event-level highlights are available in the local version.")); return; }
  const H = await get(`/highlights/${pid}?season=${season}${option ? `&option=${option}` : ""}${pen ? "&include_penalties=true" : ""}`);
  const nav = (o, p) => (location.hash = `${base || `#/players/${pid}/highlights`}?season=${season}&option=${o}${p ? "&pen=1" : ""}`);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;   // reduced motion: no animation, each clip is drawn complete
  const penBox = h("label", {}, [h("input", { type: "checkbox", checked: pen, onchange: (e) => nav(H.option, e.target.checked) }), " include penalties"]);
  const osel = h("select", { "aria-label": "Highlight type", onchange: (e) => nav(e.target.value, pen) },
    Object.entries(H.options).map(([k, v]) => h("option", { value: k, selected: k === H.option }, `${v}${k === H.default_option ? " (default)" : ""}`)));
  const card = h("section", { class: "card", style: "margin-top:12px" }, [
    h("h2", { style: "margin-top:0" }, `${H.player}: highlights ${H.season}`),
    h("div", { class: "controls" }, [osel, penBox]),
    h("p", { class: "muted small" }, `${H.option_label}${H.include_penalties ? " (penalties included)" : " (penalties excluded)"}. Total value of the 10 actions: ${sgn(H.total_value_of_10, 3)} (${H.rating_version}). ${H.caption}`)]);
  if (H.videos.length) card.append(h("p", { class: "small" }, ["Video reel: ", ...H.videos.map((v) => h("a", { href: v }, v.split("/").pop()))]));
  el.append(card);
  if (!H.clips.length) { el.append(h("p", {}, "No actions of this kind in this season.")); return; }
  const list = h("ol", { class: "list hl" });
  const svg = pitchSvg({ stripes: true }), trail = s("g"), ball = s("circle", { r: 1.1, fill: "var(--ink)", stroke: "var(--card)", "stroke-width": 0.3 }),
    lab = s("text", { x: 2, y: 4, style: "font-size:2.6px", class: "ink" });
  svg.append(trail, ball, lab);
  const cap = h("div", { class: "small", "aria-live": "polite" }), info = h("div", { class: "small muted" });
  const play = h("button", { type: "button", "aria-pressed": "false" }, "Play"), prev = h("button", { type: "button" }, "◀ Previous"),
    next = h("button", { type: "button" }, "Next ▶"), auto = h("button", { type: "button", "aria-pressed": "false" }, "Autoplay all"),
    speed = h("select", { "aria-label": "Speed" }, [0.5, 1, 2, 4].map((v) => h("option", { value: v, selected: v === 1 }, `${v}×`)));
  let ci = 0, k = 0, prog = 0, raf = null, last = 0, running = false, autoplay = false;
  const C = () => H.clips[ci], A = () => C().actions;
  const pos = (a, f) => { const ex = a.end_x ?? a.x, ey = a.end_y ?? a.y; return [a.x + (ex - a.x) * f, py(a.y + (ey - a.y) * f)]; };
  function header() {
    const c = C();
    cap.textContent = `#${c.rank} · ${c.date} ${c.home} v ${c.away} (final ${c.final_score}) · ${c.minute}' · score then ${c.score_before} · ${c.phase} · ` +
      `${c.target_type.replace("_", " ")} worth ${sgn(c.target_value, 3)}${H.option === "saves" ? ` (PSxG ${fmt(c.score, 2)})` : H.option === "shots" ? ` (xG ${fmt(c.score, 2)})` : ""}`;
    list.querySelectorAll("li").forEach((li, i) => li.classList.toggle("sel", i === ci));
  }
  function load(i) { ci = (i + H.clips.length) % H.clips.length; k = 0; prog = 0; trail.replaceChildren(); header(); draw(0); }
  function draw(f) {
    const a = A()[Math.min(k, A().length - 1)], [bx, by] = pos(a, f);
    ball.setAttribute("cx", bx); ball.setAttribute("cy", by);
    lab.textContent = a.player_id === pid ? `${a.player} — ${a.type.replace("_", " ")} ${sgn(a.value, 3)}` : "";
    info.textContent = `Action ${Math.min(k + 1, A().length)}/${A().length}: ${a.minute}' ${a.player || ""} — ${a.type.replace("_", " ")} (${a.result}), value change ${sgn(a.value, 3)}`;
  }
  function commit(a) {
    const mine = a.player_id === pid, [ex, ey] = pos(a, 1), c = mine ? "var(--c2)" : (a.team_id === A()[0].team_id ? "var(--c1)" : "var(--faint)");
    trail.append(s("line", { x1: a.x, y1: py(a.y), x2: ex, y2: ey, stroke: c, "stroke-width": mine ? 0.7 : 0.4, opacity: 0.85, "stroke-dasharray": a.type === "carry" ? "1 0.8" : null }));
    trail.append(s("circle", { cx: a.x, cy: py(a.y), r: 0.6 + Math.min(2.5, Math.abs(a.value) * 25), fill: a.value >= 0 ? "var(--over)" : "var(--under)", opacity: 0.55 },
      s("title", {}, `${a.player || ""} ${a.type}: ${sgn(a.value, 3)}`)));
    trail.append(s("text", { x: a.x + 0.8, y: py(a.y) - 0.8, style: `font-size:${mine ? 2.4 : 1.8}px`, fill: mine ? "var(--c2)" : "var(--muted)" },
      `${mine ? a.player.split(" ").pop() + " " : ""}${sgn(a.value, 3)}`));
  }
  function tick(ts) {
    if (still) { while (k < A().length) { commit(A()[k]); k++; } k = A().length - 1; draw(1); stop(); if (autoplay && ci < H.clips.length - 1) { load(ci + 1); start(); } else { autoplay = false; auto.setAttribute("aria-pressed", "false"); } return; }
    const dt = last ? (ts - last) / 1000 : 0; last = ts;
    prog += dt * +speed.value * Math.max(1.2, A().length / 4);
    while (prog >= 1 && k < A().length) { commit(A()[k]); k++; prog -= 1; }
    if (k >= A().length) {
      k = A().length - 1; draw(1); stop();
      if (autoplay && ci < H.clips.length - 1) { setTimeout(() => { load(ci + 1); start(); }, 900); }
      else { autoplay = false; auto.setAttribute("aria-pressed", "false"); }
      return;
    }
    draw(prog); raf = requestAnimationFrame(tick);
  }
  function start() { running = true; play.textContent = "Pause"; play.setAttribute("aria-pressed", "true"); last = 0; raf = requestAnimationFrame(tick); }
  function stop() { running = false; play.textContent = "Play"; play.setAttribute("aria-pressed", "false"); if (raf) cancelAnimationFrame(raf); raf = null; }
  play.addEventListener("click", () => { if (running) stop(); else { if (k >= A().length - 1 && trail.childNodes.length) load(ci); start(); } });
  prev.addEventListener("click", () => { stop(); load(ci - 1); });
  next.addEventListener("click", () => { stop(); load(ci + 1); });
  auto.addEventListener("click", () => { autoplay = !autoplay; auto.setAttribute("aria-pressed", String(autoplay)); if (autoplay) { load(0); start(); } else stop(); });
  H.clips.forEach((c, i) => list.append(h("li", {}, h("button", { type: "button", onclick: () => { stop(); load(i); } },
    [h("span", {}, `${c.rank}. ${c.minute}' ${c.home} v ${c.away} · ${c.target_type.replace("_", " ")}`), h("span", { class: "muted small" }, `${sgn(c.target_value, 3)} · ${c.date}`)]))));
  el.append(h("div", { class: "grid2", style: "margin-top:12px" }, [
    h("section", { class: "card" }, [h("div", { class: "controls" }, [play, prev, next, auto, h("label", {}, ["Speed ", speed])]),
      figure("Possession replay", "metres; his actions in orange with his name; circles = size of each value change (blue up, red down)",
        "The ball moves action by action through the whole possession; event data has no off-ball movement.", svg), cap, info]),
    h("section", { class: "card" }, [h("h3", {}, "The 10 actions"), list])]));
  load(0);
  return () => stop();
}
