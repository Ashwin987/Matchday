"""Game cards as 1080x1350 PNGs for every player with a 900-minute unit (same design as the app; initials unless a licensed photo file
exists), for social and media use.

    python src/viz/game_card.py              all cards -> reports/cards/<season>/<player_id>.png, reports/cards/index.html,
                                             data/market/photo_checklist.csv
    python src/viz/game_card.py 123761 ...   only these players

Local fonts only, no network, no external URLs in any card or in the index. Footer: the source line (card_data.FOOTER).
"""
import csv
import html
import sys
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import card_data as cd  # noqa: E402

ROOT = SRC.parent
OUT = ROOT / "reports" / "cards"
CHECKLIST = ROOT / "data" / "market" / "photo_checklist.csv"
W, H = 1080, 1350
DPI = 150
PX = 72 / DPI                                                    # points per pixel
T = {"bg": "#0B1020", "panel": "#111933", "raised": "#17213F", "line": "#263457", "text": "#F2F5FA", "muted": "#9AA6C2", "gold": "#F5B83D",
     "blue": "#4C8DFF"}


def font(names):
    have = {f.name for f in font_manager.fontManager.ttflist}
    for n in names:
        if n in have:
            return n
    return "DejaVu Sans"


DISPLAY = font(["Bahnschrift", "Arial Narrow", "DejaVu Sans"])
BODY = font(["Segoe UI", "Calibri", "DejaVu Sans"])


def lum(hex_):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    la, lb = sorted([lum(a), lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def ink_on(bg, prefer):
    """text colour on a kit colour: the club's second colour if it reads (>= 4.5:1), else white or navy, whichever reads better."""
    if contrast(bg, prefer) >= 4.5:
        return prefer
    return "#FFFFFF" if contrast(bg, "#FFFFFF") >= contrast(bg, T["bg"]) else T["bg"]


def txt(ax, x, y, s, size, color=T["text"], family=BODY, weight="normal", ha="left", va="baseline", **kw):
    return ax.text(x, y, s, fontsize=size * PX, color=color, family=family, weight=weight, ha=ha, va=va, **kw)


def render(c: dict, path: Path) -> Path:
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor(T["bg"])
    k1, k2 = c["colours"]["primary"], c["colours"]["secondary"]
    # card panel and kit stripe
    ax.add_patch(FancyBboxPatch((48, 48), W - 96, H - 150, boxstyle="round,pad=0,rounding_size=44", fc=T["panel"], ec=T["line"], lw=2))
    ax.add_patch(Rectangle((92, 48), (W - 184) * 0.7, 18, fc=k1, ec="none"))
    ax.add_patch(Rectangle((92 + (W - 184) * 0.7, 48), (W - 184) * 0.3, 18, fc=k2, ec="none"))
    # OVR and range, position and season
    if c["ovr"] is None:                                             # v5 amendment 1: fewer than 4 key measures: no rating
        txt(ax, 110, 250, "–", 190, T["gold"], DISPLAY, "bold")
        txt(ax, 116, 300, c.get("no_rating") or "Not enough data for an overall rating", 24, T["muted"])
    else:
        txt(ax, 110, 250, str(int(round(c["ovr"]))), 190, T["gold"], DISPLAY, "bold")
        txt(ax, 116, 300, f"OVR · 75 = position average · 90% range {int(round(c['ovr_lo90']))}–{int(round(c['ovr_hi90']))}", 24, T["muted"])
        if c.get("coverage"):                                        # v5 amendment 1
            txt(ax, 116, 332, c["coverage"].capitalize(), 22, T["muted"])
    txt(ax, W - 110, 200, c["group"], 84, T["text"], DISPLAY, "bold", ha="right")
    txt(ax, W - 110, 250, c["season"] + (" (rounds 1-10)" if c["season"] == "2026-27" else ""), 28, T["muted"], ha="right")
    # photo slot: licensed photo if a file exists, else initials on kit colours
    cx, cy, r = W / 2, 470, 150
    ring = Circle((cx, cy), r + 10, fc=k2, ec="none")
    ax.add_patch(ring)
    disc = Circle((cx, cy), r, fc=k1, ec="none")
    ax.add_patch(disc)
    if c.get("photo_file"):
        img = plt.imread(c["photo_file"])
        im = ax.imshow(img, extent=(cx - r, cx + r, cy + r, cy - r), zorder=3)
        im.set_clip_path(disc)
    else:
        txt(ax, cx, cy + 4, c["initials"], 128, ink_on(k1, k2), DISPLAY, "bold", ha="center", va="center")
    # name, club chip, age
    name = c["name"]
    size = 76 if len(name) <= 18 else 62 if len(name) <= 24 else 50
    txt(ax, W / 2, 720, name, size, T["text"], DISPLAY, "bold", ha="center")
    chip = f"{c['team']}"
    cw = 26 * len(chip) * 0.62 + 70
    age = f"age {c['age']}" if c["age"] is not None else ""
    aw = 26 * len(age) * 0.62 + 44 if age else 0
    x0 = W / 2 - (cw + (aw + 16 if age else 0)) / 2
    ax.add_patch(FancyBboxPatch((x0, 752), cw, 52, boxstyle="round,pad=0,rounding_size=26", fc=T["raised"], ec=T["line"], lw=1.5))
    ax.add_patch(Circle((x0 + 30, 778), 11, fc=k1, ec=k2, lw=2))
    txt(ax, x0 + 50, 778, chip, 26, T["text"], va="center")
    if age:
        ax.add_patch(FancyBboxPatch((x0 + cw + 16, 752), aw, 52, boxstyle="round,pad=0,rounding_size=26", fc=T["raised"], ec=T["line"], lw=1.5))
        txt(ax, x0 + cw + 16 + aw / 2, 778, age, 26, T["muted"], ha="center", va="center")
    # v5: the key measures, each on the 75 scale, with the value printed (two columns)
    bl = [b for b in c["blocks"] if b.get("rating") is not None][:6]
    for i, b in enumerate(bl):
        col, row = i % 2, i // 2
        x, y = 110 + col * 440, 860 + row * 74
        txt(ax, x, y + 6, str(int(round(b["rating"]))), 40, T["gold"], DISPLAY, "bold", va="center")
        lab = f"{b.get('short') or b['block']}: {b['value_text']}" if b.get("value_text") else b["block"]
        lines = textwrap.wrap(lab, 34)[:2]
        for j, line in enumerate(lines):
            txt(ax, x + 76, y - 6 - 20 * (len(lines) - 1 - j), line, 19, T["text"], va="center")
        ax.add_patch(Rectangle((x + 76, y + 14), 330, 8, fc=T["line"], ec="none"))
        ax.add_patch(Rectangle((x + 76, y + 14), 330 * max(0.02, b["rating"] / 100), 8, fc=T["blue"], ec="none"))
    # Scout summary and market value (if entered)
    y = 860 + ((len(bl) + 1) // 2) * 74 + 20
    if c.get("summary"):
        for j, line in enumerate(textwrap.wrap(c["summary"], 62)[:3]):
            txt(ax, 110, y + j * 38, line, 27, T["muted"])
        y += min(3, len(textwrap.wrap(c["summary"], 62))) * 38 + 10
    if c.get("gk_note"):                                             # v4.3: goalkeeper cards say what the rating covers
        for j, line in enumerate(textwrap.wrap(c["gk_note"], 80)):
            txt(ax, 110, y + j * 30, line, 21, T["text"])
    # footer
    for j, line in enumerate(textwrap.wrap(c["footer"], 118)[:3]):    # v5: the source footer
        txt(ax, 70, H - 74 + j * 24, line, 16, T["muted"])
    txt(ax, W - 110, 290, f"{c['minutes']:,.0f} minutes", 22, T["muted"], ha="right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=T["bg"], metadata={"Title": f"{c['name']} game card {c['season']}", "Description": c["footer"],
                                                           "Software": "tactical-platform game_card"})
    plt.close(fig)
    return path


def index_html(cards: list) -> str:
    by = {}
    for c in cards:
        by.setdefault(c["team"], []).append(c)
    parts = []
    for team in sorted(by):
        items = "".join(f'<figure><a href="{c["season"]}/{c["player_id"]}.png"><img src="{c["season"]}/{c["player_id"]}.png" width="216" height="270" '
                        f'loading="lazy" alt="{html.escape(c["name"])} game card"></a><figcaption>{html.escape(c["name"])}<br><span>{html.escape(c["group"])} · '
                        f'{c["season"]}</span></figcaption></figure>' for c in sorted(by[team], key=lambda c: c["name"]))
        parts.append(f"<section><h2>{html.escape(team)} <span>({len(by[team])})</span></h2><div class=g>{items}</div></section>")
    return ("<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content=\"width=device-width, initial-scale=1\">"
            "<title>Game cards</title><style>body{margin:0;padding:24px;background:#0B1020;color:#F2F5FA;font-family:'Segoe UI',system-ui,sans-serif}"
            "h1{font-family:Bahnschrift,'Arial Narrow',sans-serif;letter-spacing:.04em}h2{font-size:20px;margin:28px 0 8px}h2 span,figcaption span,"
            "p{color:#9AA6C2}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(216px,1fr));gap:14px}figure{margin:0}img{width:100%;height:auto;"
            "border-radius:12px;display:block}figcaption{font-size:14px;margin-top:4px}</style></head><body>"
            f"<h1>Game cards</h1><p>{len(cards)} players with a 900-minute season (each card: his latest full season with 900 minutes; 2026-27 rounds 1-10 only if he has none). 1080 x 1350 PNG. "
            "Initials on the club's colours unless a licensed photo has been added. " + html.escape(cd.FOOTER) + "</p>"
            + "".join(parts) + "</body></html>\n")


def main(pids=None, out=None):
    """out: output folder (default reports/cards); app v3.1 re-render: reports/cards/v3_1 (new files alongside the earlier cards)."""
    global OUT
    if out is not None:
        OUT = out
    t0 = time.time()
    E = cd.eligible()
    todo = [int(p) for p in (pids or E.player_id)]
    cards = []
    for i, pid in enumerate(todo, 1):
        c = cd.card(pid)
        render(c, OUT / c["season"] / f"{pid}.png")
        cards.append(c)
        if i % 50 == 0:
            print(f"{i}/{len(todo)} cards ({time.time() - t0:.0f}s)", flush=True)
    if pids is None:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "index.html").write_text(index_html(cards), encoding="utf-8", newline="\n")
        CHECKLIST.parent.mkdir(parents=True, exist_ok=True)
        with open(CHECKLIST if out is None else OUT / "photo_checklist.csv", "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["player_id", "name", "club", "has_photo"])
            for c in sorted(cards, key=lambda c: (c["team"], c["name"])):
                w.writerow([c["player_id"], c["name"], c["team"], "yes" if c.get("photo_file") else "no"])
    print(f"{len(cards)} cards in {time.time() - t0:.0f}s -> {OUT}")
    return cards


if __name__ == "__main__":
    flags = ("--v3_1", "--v4_2", "--v4_3", "--v5")
    args = [a for a in sys.argv[1:] if a not in flags]
    tag = next((f[2:] for f in flags if f in sys.argv), None)
    out = ROOT / "reports" / "cards" / tag if tag else None
    main([int(x) for x in args] or None, out=out)
