"""Scouting cards (DESCRIPTIVE and EXPLORATORY): one page per player as PNG + self-contained HTML, plus a summary image.

    python src/viz/scouting_card.py [--no-open]       builds every card in data/scouting/cards/ and the gallery section

Reusable by the app:
    from viz.scouting_card import load_card, render_png, render_html, zone_svg
    card = load_card("bruno_fernandes"); render_html(card, path); render_png(card, path)

Card data come from src/scouting_data.py (current data: 2025-26 + 2026-27 rounds 1-10; no post-move outcome).
"""
import csv
import html
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import scouting_data as sd  # noqa: E402
from viz import build_visuals as bv, pitch as PT, style  # noqa: E402

OUT = bv.OUT / "scouting"
MV = "scouting-cards"
SECTION = "scouting"
L, W = 105.0, 68.0
CAPTION = ("Descriptive context, not a forecast of results. In our tests, which club a player joins changed his outcomes "
           "little; competition for the ball (displacement) is a registered hypothesis (H-D) awaiting fresh data "
           "(2026-27 round 11 onwards).")
FORECAST_SENTENCE = ("The M0 forecast has no club terms, so it is about the same at every club: it describes the player, "
                     "not the fit.")


def load_card(slug: str) -> dict:
    return json.loads((sd.CARDS / f"{slug}.json").read_text(encoding="utf-8"))


def short_note(c: dict) -> str:
    if c["top_user"] is None:
        return "no regular in his role"
    s = c["top_user"].split()[-1]
    d = c["displacement"]
    if d > sd.DISP_BAND:
        return f"takes over from {s}"
    if d >= -sd.DISP_BAND:
        return f"shares the ball with {s}"
    return f"competes with {s} (uses more)"


def disp_txt(c: dict) -> str:
    return "—" if c["top_user"] is None else f"{c['displacement'] * 100:+.1f} pts"


def age_txt(card: dict) -> str:
    return f" · age {card['age']}" if card["age"] is not None else ""


def zgrid(card, which) -> np.ndarray:
    z = card["zones"]
    if which == "diff":
        return np.asarray(z["predicted"]) - np.asarray(z["now"])
    return np.asarray(z[which])


# ---------------------------------------------------------------------------------------------- SVG (HTML)
def _hex(rgba) -> str:
    return "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in rgba[:3])


def zone_svg(values, title: str, diverging=False, vmax=None, width=300) -> str:
    """6 x 3 on-ball zone shares on a pitch (attacking left to right; the team's left flank at the top)."""
    nx, ny = 6, 3
    v = np.asarray(values, float).reshape(nx, ny)
    vmax = vmax or (max(abs(v).max(), 1e-9) if diverging else max(v.max(), 1e-9))
    cm = style.div_cmap("light") if diverging else style.seq_cmap("light")
    cells = []
    for ix in range(nx):
        for iy in range(ny):
            val = v[ix, iy]
            t = 0.5 + 0.5 * np.clip(val / vmax, -1, 1) if diverging else float(np.clip(val / vmax, 0, 1))
            x, y = ix * L / nx, (ny - 1 - iy) * W / ny
            txt = f"{val * 100:+.1f}" if diverging else f"{val:.0%}"
            dark = (abs(val) if diverging else val) > 0.6 * vmax
            cells.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{L / nx:.2f}" height="{W / ny:.2f}" fill="{_hex(cm(t))}" '
                         f'opacity="0.9"><title>{html.escape(txt)}</title></rect>'
                         f'<text x="{x + L / nx / 2:.2f}" y="{y + W / ny / 2 + 1.6:.2f}" font-size="4.4" text-anchor="middle" '
                         f'fill="{"#fff" if dark else "currentColor"}">{txt}</text>')
    lines = ('<g fill="none" stroke="currentColor" stroke-opacity="0.55" stroke-width="0.4">'
             f'<rect x="0" y="0" width="{L}" height="{W}"/><line x1="{L / 2}" y1="0" x2="{L / 2}" y2="{W}"/>'
             f'<circle cx="{L / 2}" cy="{W / 2}" r="9.15"/><rect x="0" y="{W / 2 - 20.16}" width="16.5" height="40.32"/>'
             f'<rect x="{L - 16.5}" y="{W / 2 - 20.16}" width="16.5" height="40.32"/></g>')
    return (f'<figure class="zone"><svg viewBox="-1 -1 {L + 2} {W + 2}" width="{width}" role="img" '
            f'aria-label="{html.escape(title)}">{"".join(cells)}{lines}</svg><figcaption>{html.escape(title)}</figcaption></figure>')


def strip_svg(card, width=520, height=70) -> str:
    f = card["forecast"]
    xs = [s["forecast"] for s in f["strip"]]
    lo, hi = min(xs + [f["lo90"]]), max(xs + [f["hi90"]])
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    X = lambda v: 10 + (v - lo) / (hi - lo) * (width - 20)  # noqa: E731
    rng = np.random.default_rng(0)
    dots = "".join(f'<circle cx="{X(v):.1f}" cy="{30 + rng.uniform(-9, 9):.1f}" r="3" class="peer"><title>'
                   f'{html.escape(s["player_name"])}: {v:.3f}</title></circle>' for s, v in zip(f["strip"], xs))
    me = (f'<line x1="{X(f["lo90"]):.1f}" x2="{X(f["hi90"]):.1f}" y1="30" y2="30" class="ci"/>'
          f'<circle cx="{X(f["value"]):.1f}" cy="30" r="6" class="me"><title>{html.escape(card["name"])}: {f["value"]:.3f} '
          f'[{f["lo90"]:.3f}, {f["hi90"]:.3f}]</title></circle>')
    ticks = "".join(f'<text x="{X(t):.1f}" y="{height - 4}" font-size="10" text-anchor="middle" class="muted">{t:.2f}</text>'
                    for t in np.linspace(lo, hi, 6)[1:-1])
    return f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="forecast strip">{dots}{me}{ticks}</svg>'


def render_html(card: dict, path: Path) -> Path:
    from build_player_tables import data_version
    e = html.escape
    f = card["forecast"]
    flag = ' <span class="badge warn">role differs from listed position</span>' if card["role_position_flag"] else ""
    age = age_txt(card)
    risk = "".join(
        f'<div class="bar"><span class="lab">{e(r["label"])}{" <em>(exploratory)</em>" if r["exploratory"] else ""}</span>'
        f'<span class="track"><span class="fill" style="width:{r["percentile"]:.0f}%"></span></span>'
        f'<span class="val">{r["percentile"]:.0f}</span></div>' for r in card["risk"])
    rows = "".join(
        f'<tr class="{"cur" if c["is_current"] else ""}"><td>{e(c["team"])}{" (current)" if c["is_current"] else ""}</td>'
        f'<td>{c["mismatch"]:.2f}{" <span class=badge>league mean</span>" if c["template_source"] != "team" else ""}</td>'
        f'<td>{disp_txt(c)}</td>'
        f'<td>{e(c["top_user"] or "—")}</td><td>{e(c["note"])}</td></tr>' for c in card["clubs"])
    maps = (zone_svg(zgrid(card, "now"), "Current profile: share of on-ball actions per zone", vmax=0.25)
            + zone_svg(zgrid(card, "predicted"), f"Predicted after a move (league-role blend, w = {card['zones']['w_league']:.2f})", vmax=0.25)
            + zone_svg(zgrid(card, "diff"), "Difference (percentage points; blue = more, red = less)", diverging=True, vmax=0.03))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(card['name'])} scouting card</title><style>
:root{{--bg:#fbfbf9;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e3de;--accent:#2a78d6;--me:#e8663d;--warn:#b5651d;--track:#ecebe6}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#161615;--ink:#ecebe6;--muted:#a3a29c;--line:#33322f;--accent:#6da7ec;--me:#f08a63;--warn:#e0a060;--track:#2b2a28}}}}
:root[data-theme="dark"]{{--bg:#161615;--ink:#ecebe6;--muted:#a3a29c;--line:#33322f;--accent:#6da7ec;--me:#f08a63;--warn:#e0a060;--track:#2b2a28}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "Segoe UI",system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:20px 16px 40px}}h1{{margin:0;font-size:26px}}h2{{font-size:16px;margin:26px 0 6px}}
.sub,.muted,figcaption,.cap{{color:var(--muted)}}.cap{{font-size:12.5px}}.label{{display:inline-block;font-size:11.5px;border:1px solid var(--line);border-radius:10px;padding:1px 8px;color:var(--muted)}}
.badge{{font-size:11px;border:1px solid var(--line);border-radius:8px;padding:0 6px;color:var(--muted);white-space:nowrap}}.badge.warn{{color:var(--warn);border-color:var(--warn)}}
.maps{{display:flex;flex-wrap:wrap;gap:12px}}.zone{{margin:0;flex:1 1 280px;max-width:340px}}.zone svg{{width:100%;height:auto;color:var(--ink)}}figcaption{{font-size:12px}}
.peer{{fill:var(--muted);opacity:.45}}.me{{fill:var(--me)}}.ci{{stroke:var(--me);stroke-width:3}}svg .muted{{fill:var(--muted)}}
.bar{{display:grid;grid-template-columns:minmax(0,1fr) 160px 32px;gap:8px;align-items:center;margin:4px 0}}.track{{height:10px;background:var(--track);border-radius:5px;overflow:hidden}}
.fill{{display:block;height:100%;background:var(--accent)}}.val{{text-align:right;font-variant-numeric:tabular-nums}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{color:var(--muted);font-weight:600}}td:nth-child(2),td:nth-child(3){{font-variant-numeric:tabular-nums;white-space:nowrap}}tr.cur td{{font-weight:600}}
footer{{max-width:1100px;margin:0 auto;padding:0 16px 24px;color:var(--muted);font-size:11px}}
@media (max-width:600px){{.bar{{grid-template-columns:minmax(0,1fr) 90px 28px}}}}
</style></head><body><main>
<span class="label">{e(sd.LABEL)}</span>
<h1>{e(card['name'])}</h1>
<div class="sub">{e(card['team'])} · roles-v1 role {card['role']}: {e(card['role_name'])} (listed {e(card['listed_position'] or '?')}){flag}{age} · {card['minutes_current_data']:.0f} minutes in 2025-26 + 2026-27 r1-10 (profile: {e(card['profile_unit']['season'])} {e(card['profile_unit']['team'])}, {card['profile_unit']['minutes']:.0f} min)</div>
<h2>How good</h2>
<div>M0 forecast of rating value per 90: <strong>{f['value']:.3f}</strong> (90% interval {f['lo90']:.3f} to {f['hi90']:.3f}); dots = the {len(f['strip'])} players in the same role.</div>
{strip_svg(card)}
<div class="cap">{e(FORECAST_SENTENCE)}</div>
<h2>How his game would change</h2>
<div class="maps">{maps}</div>
<div class="cap">Attacking left to right; the team's left flank at the top. The prediction blends his profile with the league-wide template of his role (w from the exploratory robustness check), which predicted post-move profiles at least as well as any one club's template.</div>
<h2>Risk</h2><div class="cap">Percentile among {card['risk'][1]['n_peers']} players in the same role (higher = more of it).</div>{risk}
<h2>The clubs</h2>
<div class="tw"><table><thead><tr><th>Club</th><th>How it uses his role (mismatch)</th><th>Displacement</th><th>Club's top ball-user in role</th><th>Note</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="cap">Displacement = his usage minus the club's top ball-user in his role (percentage points of team on-ball actions; positive = he would be the main ball-user). Lower mismatch = the club uses the role more like he plays it. "league mean" = the club has fewer than 2 players in the role, so the league role template is used. {e(CAPTION)}</p>
</main><footer>{e(style.footer_text(data_version(), MV, "2025-26 + 2026-27 r1-10", len(f['strip']), "players in role"))}</footer></body></html>"""
    path.write_text(page, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------------- PNG
def grid(ax, vals, vmax, diverging=False, th=None):
    PT.draw_pitch(ax, "full", "horizontal", "light", lw=0.6, pad=1.0)
    g = np.asarray(vals, float).reshape(6, 3)
    cm = style.div_cmap("light") if diverging else style.seq_cmap("light")
    for ix in range(6):
        for iy in range(3):
            v = g[ix, iy]
            c = cm(float(0.5 + 0.5 * np.clip(v / vmax, -1, 1))) if diverging else cm(float(min(1.0, max(0.0, v) / vmax)))
            ax.add_patch(Rectangle((ix * L / 6, iy * W / 3), L / 6, W / 3, color=c, alpha=0.85, zorder=1, lw=0))
            ax.text(ix * L / 6 + L / 12, iy * W / 3 + W / 6, f"{v * 100:+.1f}" if diverging else f"{v:.0%}", ha="center",
                    va="center", fontsize=6, color="white" if abs(v) > 0.6 * vmax else th["ink"], zorder=3)


def render_png(card: dict, path: Path) -> Path:
    from build_player_tables import data_version
    th, cols = style.THEMES["light"], style.palette("light")
    f = card["forecast"]
    fig = style.figure((13.333, 10.5))
    flag = "  [role differs from listed position]" if card["role_position_flag"] else ""
    fig.text(0.03, 0.965, card["name"], fontsize=20, fontweight="semibold", color=th["ink"], va="top")
    fig.text(0.03, 0.925, f"{card['team']} · roles-v1 role {card['role']}: {card['role_name']} (listed {card['listed_position']}){flag}"
             f"{age_txt(card)} · {card['minutes_current_data']:.0f} min "
             f"(2025-26 + 2026-27 r1-10; profile {card['profile_unit']['season']} {card['profile_unit']['team']})",
             fontsize=9.5, color=th["muted"], va="top")
    fig.text(0.97, 0.965, sd.LABEL.upper(), fontsize=8, color=th["muted"], ha="right", va="top")
    # how good
    ax = fig.add_axes([0.04, 0.765, 0.43, 0.075])
    xs = np.array([s["forecast"] for s in f["strip"]])
    ax.scatter(xs, np.random.default_rng(0).uniform(-0.3, 0.3, len(xs)), s=14, color=th["faint"], alpha=0.8, lw=0)
    ax.plot([f["lo90"], f["hi90"]], [0, 0], color=cols[1], lw=3)
    ax.scatter([f["value"]], [0], s=70, color=cols[1], zorder=3, edgecolor="white")
    ax.set_yticks([]), ax.set_ylim(-0.6, 0.6)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7.5)
    fig.text(0.03, 0.885, "How good", fontsize=12, fontweight="semibold", color=th["ink"])
    fig.text(0.03, 0.862, f"M0 forecast of rating value per 90: {f['value']:.3f} (90% interval {f['lo90']:.3f} to {f['hi90']:.3f}); "
             f"grey = the {len(xs)} players in his role", fontsize=8.3, color=th["ink"])
    fig.text(0.03, 0.728, FORECAST_SENTENCE, fontsize=7.6, color=th["muted"])
    # zone maps
    fig.text(0.03, 0.69, "How his game would change", fontsize=12, fontweight="semibold", color=th["ink"])
    for j, (which, lab, vm, dv_) in enumerate((("now", "current profile", 0.25, False),
                                              ("predicted", f"after a move (league blend, w = {card['zones']['w_league']:.2f})", 0.25, False),
                                              ("diff", "difference (pts; blue more, red less)", 0.03, True))):
        a = fig.add_axes([0.03 + j * 0.152, 0.5, 0.145, 0.16])
        grid(a, zgrid(card, which), vm, dv_, th)
        a.set_title(lab, fontsize=7.4, color=th["muted"], pad=2)
    fig.text(0.03, 0.485, "On-ball action share per zone; attacking left to right, team's left at the top.", fontsize=7.2, color=th["muted"])
    # risk
    fig.text(0.03, 0.44, "Risk", fontsize=12, fontweight="semibold", color=th["ink"])
    fig.text(0.03, 0.418, f"Percentile among {card['risk'][1]['n_peers']} players in his role (higher = more of it)", fontsize=8, color=th["muted"])
    ax = fig.add_axes([0.25, 0.07, 0.2, 0.33])
    rk = card["risk"]
    for i, r in enumerate(rk):
        ax.barh(i, 100, color=th["grid"], height=0.55)
        ax.barh(i, r["percentile"], color=cols[0], height=0.55)
        ax.text(102, i, f"{r['percentile']:.0f}", va="center", fontsize=7.8, color=th["ink"])
        lab = r["label"].split(":")[0].replace(" (exploratory)", "") + (" (exploratory)" if r["exploratory"] else "")
        fig.text(0.03, 0.07 + 0.33 * (1 - (i + 0.5) / len(rk)), lab, fontsize=7.8, color=th["ink"], va="center")
    ax.set_xlim(0, 112), ax.set_ylim(len(rk) - 0.5, -0.5), ax.axis("off")
    # clubs
    fig.text(0.5, 0.885, "The clubs", fontsize=12, fontweight="semibold", color=th["ink"])
    hdr = [(0.5, "club"), (0.64, "mismatch"), (0.715, "displacement"), (0.80, "top ball-user in role · note")]
    for x, h in hdr:
        fig.text(x, 0.86, h, fontsize=7.6, color=th["muted"], fontweight="semibold")
    top, step = 0.84, 0.0345
    dmax = max([abs(c["displacement"]) for c in card["clubs"] if c["top_user"]] + [0.03])
    for i, c in enumerate(card["clubs"]):
        y = top - i * step
        wt = "semibold" if c["is_current"] else "normal"
        fig.text(0.5, y, c["team"] + (" (current)" if c["is_current"] else ""), fontsize=7.8, color=th["ink"], va="center", fontweight=wt)
        fig.text(0.64, y, f"{c['mismatch']:.2f}" + (" *" if c["template_source"] != "team" else ""), fontsize=7.8,
                 color=th["ink"] if c["template_source"] == "team" else th["muted"], va="center")
        if c["top_user"]:
            d = c["displacement"]
            x0 = 0.757
            w = 0.035 * d / dmax
            fig.patches.append(Rectangle((min(x0, x0 + w), y - 0.007), abs(w), 0.014, transform=fig.transFigure,
                                         color=cols[0] if d >= 0 else style.DIVERGING_POLES["under"], alpha=0.8))
            fig.text(0.715, y, f"{d * 100:+.1f}", fontsize=7.4, color=th["ink"], va="center")
        fig.text(0.80, y, (c["top_user"] or "—") + " · " + short_note(c), fontsize=7.0, color=th["ink"], va="center")
    fig.text(0.5, 0.115, "mismatch = distance to the club's role template (lower = the club uses the role more like he plays it; "
             "* = fewer than 2 players in the role, league mean).\ndisplacement = his usage minus the club's top ball-user in "
             "his role (percentage points of team on-ball actions; + = he would be the main ball-user).",
             fontsize=7, color=th["muted"], va="top")
    import textwrap
    fig.text(0.5, 0.06, "\n".join(textwrap.wrap(CAPTION, 120)), fontsize=7, color=th["muted"], va="top")
    return style.save(fig, path, style.footer_text(data_version(), MV, "2025-26 + 2026-27 r1-10", len(xs), "players in role"))


def summary_png(cards: list, path: Path) -> Path:
    from build_player_tables import data_version
    th, cols = style.THEMES["light"], style.palette("light")
    fig = style.figure((14, 7.4))
    for k, card in enumerate(cards):
        ax = fig.add_axes([0.05 + (k % 5) * 0.19, 0.5 - (k // 5) * 0.4, 0.165, 0.29])
        cl = [c for c in card["clubs"] if c["top_user"]]
        x = np.array([c["mismatch"] for c in cl])
        y = np.array([c["displacement"] for c in cl]) * 100
        lg = np.array([c["template_source"] != "team" for c in cl])
        ax.axhline(0, color=th["axis"], lw=0.7)
        ax.scatter(x[~lg], y[~lg], s=16, color=cols[0], lw=0)
        ax.scatter(x[lg], y[lg], s=16, facecolor="none", edgecolor=th["muted"], lw=0.8)
        for c in card["clubs"]:
            if c["is_current"] and c["top_user"]:
                ax.scatter([c["mismatch"]], [c["displacement"] * 100], s=60, facecolor="none", edgecolor=cols[1], lw=1.6)
        for i in list(np.argsort(y)[:1]) + list(np.argsort(y)[-1:]):
            ax.annotate(cl[i]["team"], (x[i], y[i]), fontsize=6, color=th["muted"], xytext=(3, 2), textcoords="offset points")
        ax.set_title(f"{card['name']} ({card['team']})", fontsize=8.5, loc="left")
        ax.tick_params(labelsize=6.5)
        if k % 5 == 0:
            ax.set_ylabel("displacement (pts)", fontsize=7.5)
        if k >= 5:
            ax.set_xlabel("mismatch with the club's role template", fontsize=7.5)
    fig.text(0.02, 0.95, "Scouting: displacement vs mismatch at the 20 clubs, ten players  (descriptive and exploratory)",
             fontsize=12, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.91, "Each dot = a club with a current player in his role (hollow = fewer than 2 role players, league-mean "
             "template; orange ring = his current club). Up = he would be the main ball-user; right = the club uses the role "
             "less like he plays it.\n" + CAPTION, fontsize=7.8, color=th["muted"], va="top")
    return style.save(fig, path, style.footer_text(data_version(), MV, "2025-26 + 2026-27 r1-10", len(cards), "players"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    order = json.loads((sd.OUT / "players.json").read_text(encoding="utf-8"))["cards"]
    cards = [load_card(sd.slug(n)) for n in order]
    new = []
    with style.theme("light"):
        for c in cards:
            new.append((render_png(c, OUT / f"card_{c['slug']}.png"), "static", f"{c['name']}: scouting card (descriptive and exploratory)."))
            plt.close("all")
            new.append((render_html(c, OUT / f"card_{c['slug']}.html"), "interactive",f"{c['name']}: scouting card page with SVG zone maps (descriptive and exploratory)."))
        new.append((summary_png(cards, OUT / "summary_displacement_vs_mismatch.png"), "static",
                    "Displacement vs mismatch at the 20 clubs for the ten players (descriptive and exploratory)."))
    man = bv.Manifest(data_version())
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != SECTION]
    for p, kind, cap in new:
        man.add(p, kind, SECTION, MV, cap, "2025-26 + 2026-27 r1-10")
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, data_version(), MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    plt.close("all")
    return [Path(p).name for p, _, _ in new]


if __name__ == "__main__":
    print(build(open_browser="--no-open" not in sys.argv))
