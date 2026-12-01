"""Position cards v2 (reports/visuals/positions_v2/): metrics grouped under block headings with quotas, wrapped labels,
hybrid flag, goalkeeper goals prevented with 90% interval bars. Reuses the v1 map helpers (read only).

    python src/viz/position_card_v2.py [--no-open]

Reusable by the app:  card_data(player_id, season=None) -> dict;  render_png(card, path).
"""
import csv
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import positions_v2 as v2  # noqa: E402
from viz import build_visuals as bv, position_card as pc1, style  # noqa: E402

OUT = bv.OUT / "positions_v2"
MV = "positions-v2"
SECTION = "positions_v2"
EXAMPLES = pc1.EXAMPLES + [108226]                    # + Mohamed Salah (W check); player_id only
SEASON_PREF = ["2025-26", "2024-25"]


def unit_for(pid, season=None):
    U = pd.read_parquet(v2.OUT / "units.parquet")
    u = U[(U.player_id == pid) & U.peer]
    for s in ([season] if season else SEASON_PREF):
        if (u.season == s).any():
            return u[u.season == s].sort_values("minutes").iloc[-1]
    return None


def card_data(pid: int, season: str | None = None) -> dict | None:
    u = unit_for(pid, season)
    if u is None:
        return None
    T = pd.read_parquet(v2.OUT / "player_season_metrics.parquet")
    row = T[(T.season == u.season) & (T.player_id == pid) & (T.team_id == u.team_id)].iloc[0]
    tp = json.loads(v2.TEMPLATES.read_text(encoding="utf-8"))["groups"][u.group]
    gki = None
    if u.group == "GK":
        G = pd.read_parquet(v2.OUT / "gk_goals_prevented_intervals.parquet")
        gki = G[(G.season == u.season) & (G.player_id == pid) & (G.team_id == u.team_id)]
        gki = None if gki.empty else gki.iloc[0].to_dict()
    blocks = []
    for b in tp["blocks"]:
        items = []
        for m in b["chosen"]:
            k = m["metric"]
            it = {**m, "value": None if pd.isna(row[k]) else float(row[k]),
                  "percentile": None if pd.isna(row[f"{k}_pct"]) else float(row[f"{k}_pct"])}
            if gki and k == "gk_goals_prevented_p90":
                it["interval90"] = [gki["gp_p90_lo90"], gki["gp_p90_hi90"]]
            if gki and k == "gk_goals_prevented_per_sot":
                it["interval90"] = [gki["gp_sot_lo90"], gki["gp_sot_hi90"]]
            items.append(it)
        blocks.append({"block": b["block"], "quota": b["quota"], "items": items, "unfilled": b["unfilled"], "note": b.get("note")})
    peers = int(((T.season == u.season) & (T.group == u.group) & T.peer).sum())
    age = None
    ap = v2.ROOT / "data" / "scouting" / "player_ages.parquet"
    if ap.exists():
        a = pd.read_parquet(ap)
        age = None if (a.player_id == pid).sum() == 0 else int(a[a.player_id == pid].age.iloc[0])
    d = {"player_id": int(pid), "name": u.player_name, "team": u.team, "team_id": int(u.team_id), "season": u.season,
         "group": u.group, "share": float(u.share), "hybrid": bool(u.hybrid),
         "second_group": None if not u.hybrid else u.second_group, "second_share": None if not u.hybrid else float(u.second_share),
         "roles_v1_role": None if pd.isna(u.roles_v1_role) else int(u.roles_v1_role), "minutes": float(u.minutes), "age": age,
         "peers": peers, "label": u.label, "blocks": blocks, "goals_prevented": gki}
    u1 = u.copy()
    d["maps"] = pc1.maps_for(pid, u1)
    return d


def age_txt(d):
    return f" · age {d['age']}" if d.get("age") else ""


def render_png(d: dict, path: Path) -> Path:
    from build_player_tables import data_version
    th, cols = style.THEMES["light"], style.palette("light")
    GOOD, BAD, NEU = cols[2], style.DIVERGING_POLES["under"], th["faint"]
    rows = sum(1.5 + len(b["items"]) + (0.75 if (b["unfilled"] or b.get("note")) else 0) for b in d["blocks"])
    H = max(8.6, 2.4 + 0.42 * rows)
    fig = style.figure((13.333, H))
    top = 1 - 0.55 / H
    fig.text(0.03, top, d["name"], fontsize=19, fontweight="semibold", color=th["ink"], va="top")
    hyb = (f" · HYBRID: {d['group']} {d['share']:.0%} / {d['second_group']} {d['second_share']:.0%}" if d["hybrid"] else
           f" ({d['share']:.0%} of minutes)")
    fig.text(0.03, top - 0.45 / H, f"{d['team']} · {d['season']} ({d['label']}) · position group {d['group']}{hyb} · roles-v1 role "
             f"{d['roles_v1_role'] or '–'} (not used for peers) · {d['minutes']:.0f} min{age_txt(d)}", fontsize=9,
             color=th["muted" if not d["hybrid"] else "ink"], va="top")
    fig.text(0.03, top - 0.85 / H, f"Percentile among {d['peers']} {d['group']} players with 900+ minutes, {d['season']}. "
             "Green = higher is good, red = higher is bad, grey = neutral; faint diamond = corrected split-half reliability (x 100).",
             fontsize=8, color=th["muted"], va="top")
    # bars
    y0, step = top - 1.35 / H, 0.42 / H
    x_lab, x_bar, w_bar = 0.03, 0.27, 0.17
    y = y0
    for b in d["blocks"]:
        head = f"{b['block'].upper()}  ({len(b['items'])} of {b['quota']})"
        fig.text(x_lab, y, head, fontsize=9, fontweight="semibold", color=th["ink"], va="center")
        y -= step * 0.75
        if b["unfilled"] or b.get("note"):
            fig.text(x_lab, y, "\n".join(textwrap.wrap(b.get("note") or b["unfilled"], 110)), fontsize=6.4, color=th["muted"], va="center")
            y -= step * 0.75
        for m in b["items"]:
            c = GOOD if m["direction"] == "good" else BAD if m["direction"] == "bad" else NEU
            ax = fig.add_axes([x_bar, y - step * 0.32, w_bar, step * 0.64])
            ax.barh(0, 100, color=th["grid"], height=1)
            if m["percentile"] is not None:
                ax.barh(0, m["percentile"], color=c, height=1)
            if m.get("reliability"):
                ax.scatter([100 * m["reliability"]], [0], marker="D", s=14, color=th["ink"], alpha=0.25, zorder=3, lw=0)
            ax.set_xlim(0, 100), ax.set_ylim(-0.5, 0.5), ax.axis("off")
            fig.text(x_bar + w_bar + 0.006, y, "–" if m["percentile"] is None else f"{m['percentile']:.0f}", fontsize=8,
                     color=th["ink"], va="center")
            v = "–" if m["value"] is None else (f"{m['value']:.2f}" if abs(m["value"]) < 100 else f"{m['value']:.0f}")
            extra = ""
            if m.get("interval90"):
                extra = f"  90% [{m['interval90'][0]:+.2f}, {m['interval90'][1]:+.2f}]"
            rl = "n/a" if m.get("reliability") is None else f"{m['reliability']:.2f}"
            lines = textwrap.wrap(m["label"], 44)
            meta = f"{v}{extra} · rel. {rl} ({m['reliability_label']})" + (" · NOISY OVER ONE SEASON" if m.get("always_shown") else "")
            fig.text(x_lab, y, "\n".join(lines + [meta]), fontsize=6.9, color=BAD if m.get("always_shown") and False else th["ink"],
                     va="center", linespacing=1.15)
            y -= step
    # goals prevented interval chart (GK)
    gp = d.get("goals_prevented")
    mp, g = d["maps"], d["group"]
    if g == "GK" and gp:
        a = fig.add_axes([0.53, 0.7, 0.4, 0.06])
        a.axvline(0, color=th["axis"], lw=0.8)
        a.plot([gp["gp_p90_lo90"], gp["gp_p90_hi90"]], [0, 0], color=cols[0], lw=4, solid_capstyle="round")
        a.scatter([gp["goals_prevented_p90"]], [0], s=60, color=cols[0], zorder=3, edgecolor="white")
        a.set_yticks([]), a.set_ylim(-1, 1)
        for s_ in ("left", "right", "top"):
            a.spines[s_].set_visible(False)
        a.tick_params(labelsize=7)
        a.set_title(f"Goals prevented per 90: {gp['goals_prevented_p90']:+.3f}, 90% match-bootstrap interval "
                    f"[{gp['gp_p90_lo90']:+.3f}, {gp['gp_p90_hi90']:+.3f}] ({gp['sot_faced']} shots on target).\nNoisy over one season; "
                    "baseline PSxG (the v2 PSxG model is CV-validated, test pending)", fontsize=7.4, color=th["ink"], loc="left")
    # maps (v1 drawing code, placed on the right)
    R1, R2 = [0.52, 0.42, 0.44, 0.3], [0.52, 0.06, 0.44, 0.3]
    if g == "GK":
        R1 = [0.52, 0.36, 0.44, 0.25]
        R2 = [0.52, 0.04, 0.44, 0.27]
    _maps(fig, d, R1, R2, th, cols, GOOD, BAD)
    return style.save(fig, path, style.footer_text(data_version(), MV, d["season"], d["peers"], f"{d['group']} peers"))


def _maps(fig, d, R1, R2, th, cols, GOOD, BAD):
    mp, g = d["maps"], d["group"]
    pa = pc1._pitch_ax
    if g in ("CB", "FB"):
        a = pa(fig, R1, "Defensive actions by type", th)
        tc = {"Tackle": cols[0], "Interception": cols[1], "BallRecovery": cols[2], "Clearance": cols[3], "Block": cols[6]}
        for t, c in tc.items():
            p = [r for r in mp["defensive"] if r["type"] == t]
            a.scatter([r["x_m"] for r in p], [r["y_m"] for r in p], s=7, color=c, alpha=0.7, lw=0, label=f"{t} ({len(p)})")
        a.legend(fontsize=6.3, loc="upper right", bbox_to_anchor=(1.0, -0.01), ncol=5, frameon=False)
        b = pa(fig, R2, "Duels: aerial (circles), ground (squares); won green, lost red; × = dribbled past", th)
        for r in mp["aerials"]:
            b.scatter(r["x_m"], r["y_m"], s=9, marker="o", color=GOOD if r["won"] else BAD, alpha=0.6, lw=0)
        for r in mp["ground"]:
            b.scatter(r["x_m"], r["y_m"], s=9, marker="s", color=GOOD if r["won"] else BAD, alpha=0.6, lw=0)
        for r in mp["dribbled_past"]:
            b.scatter(r["x_m"], r["y_m"], s=14, marker="x", color=th["ink"], alpha=0.55, lw=0.8)
    elif g == "DM/CM":
        a = pa(fig, R1, f"Ball recoveries ({len(mp['recoveries'])})", th)
        a.scatter([r["x_m"] for r in mp["recoveries"]], [r["y_m"] for r in mp["recoveries"]], s=8, color=cols[2], alpha=0.65, lw=0)
        b = pa(fig, R2, f"Progressive passes ({len(mp['prog_passes'])})", th)
        for r in mp["prog_passes"]:
            b.annotate("", (r["end_x_m"], r["end_y_m"]), (r["x_m"], r["y_m"]),
                       arrowprops=dict(arrowstyle="-|>", color=cols[0], lw=0.5, alpha=0.45, mutation_scale=5))
    elif g in ("AM", "W", "ST"):
        a = pa(fig, R1, f"Shots (non-penalty): size = xG, filled = goal ({len(mp['shots'])})", th)
        for r in mp["shots"]:
            a.scatter(r["x"], r["y"], s=8 + 260 * r["xg"], facecolor=GOOD if r["goal"] else "none",
                      edgecolor=GOOD if r["goal"] else cols[0], lw=0.7, alpha=0.75)
        b = pa(fig, R2, f"Chances created: key passes ({len(mp['chances'])}); orange = assist", th)
        for r in mp["chances"]:
            b.annotate("", (r["end_x_m"], r["end_y_m"]), (r["x_m"], r["y_m"]),
                       arrowprops=dict(arrowstyle="-|>", color=cols[1] if r["assist"] else cols[0], lw=0.7, alpha=0.6, mutation_scale=6))
    elif g == "GK":
        a = fig.add_axes(R1)
        a.add_patch(Rectangle((pc1.GOAL_Y[0], 0), pc1.GOAL_Y[1] - pc1.GOAL_Y[0], pc1.GOAL_Z, fill=False, color=th["ink"], lw=1.6))
        for r in mp["goal_mouth"]:
            a.scatter(r["goal_mouth_y"], r["goal_mouth_z"], s=10 + 220 * r["psxg"], facecolor=BAD if r["goal"] else "none",
                      edgecolor=BAD if r["goal"] else cols[0], lw=0.7, alpha=0.75)
        a.set_xlim(pc1.GOAL_Y[0] - 0.8, pc1.GOAL_Y[1] + 0.8), a.set_ylim(-1, pc1.GOAL_Z + 6)
        a.set_aspect(2.44 / pc1.GOAL_Z), a.axis("off")
        ng, ps = sum(r["goal"] for r in mp["goal_mouth"]), sum(r["psxg"] for r in mp["goal_mouth"])
        a.set_title(f"Shots on target faced ({len(mp['goal_mouth'])}), keeper's view: size = PSxG, red = goal; PSxG {ps:.1f} vs {ng} goals",
                    fontsize=8, color=th["ink"], loc="left")
        b = pa(fig, R2, "Claims (green won, red dropped), punches (orange),\nsweeper actions (blue), smothers (purple)", th)
        cmap = {"Punch": cols[1], "KeeperSweeper": cols[0], "Smother": cols[6]}
        for r in mp["claims"]:
            b.scatter(r["x_m"], r["y_m"], s=12, color=(GOOD if r["won"] else BAD) if r["type"] == "Claim" else cmap[r["type"]],
                      alpha=0.7, lw=0)
        b.set_xlim(-2, 45)


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    new, built, skipped = [], [], []
    with style.theme("light"):
        for pid in EXAMPLES:
            d = card_data(pid)
            if d is None:
                skipped.append(pid)
                continue
            (v2.OUT / "cards").mkdir(exist_ok=True)
            (v2.OUT / "cards" / f"{pc1.slug(d['name'])}.json").write_text(
                json.dumps({k: v for k, v in d.items() if k != "maps"}, indent=1, ensure_ascii=False, default=v2.v1._d), encoding="utf-8")
            p = render_png(d, OUT / f"position_card_v2_{pc1.slug(d['name'])}.png")
            plt.close("all")
            new.append((p, f"{d['name']} ({d['group']}{', hybrid' if d['hybrid'] else ''}, {d['season']}): position card v2, block panels."))
            built.append(d["name"])
    (v2.OUT / "cards_built.json").write_text(json.dumps({"built": built, "skipped_player_ids": skipped}, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    man = bv.Manifest(data_version())
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != SECTION]
    for p, cap in new:
        man.add(p, "static", SECTION, MV, cap, "2024-25 / 2025-26")
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, data_version(), MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    return built, skipped


if __name__ == "__main__":
    print(build(open_browser="--no-open" not in sys.argv))
