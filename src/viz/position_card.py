"""Position cards: percentile bars against position-group peers plus position-relevant maps (reports/visuals/positions/).

    python src/viz/position_card.py [--no-open]       builds the example cards and adds the gallery section

Reusable by the app:
    from viz.position_card import card_data, render_png
    d = card_data(player_id, season)          # dict: panel metrics, values, percentiles, reliability, map points
    render_png(d, path)

Data: data/positions/ (src/positions.py); config/position_templates.json for each group's default panel. Colours: green =
higher is good, red = higher is bad, grey = neutral; the faint diamond on each bar marks the metric's split-half reliability.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import positions as pos  # noqa: E402
from viz import build_visuals as bv, pitch as PT, style  # noqa: E402

OUT = bv.OUT / "positions"
MV = "positions-v1"
SECTION = "positions"
EXAMPLES = [319785, 334087, 95408, 115726, 332325, 123761, 367185, 315227, 276366]   # player_id (names resolved from data)
SEASON_PREF = ["2025-26", "2024-25"]
GOAL_Y = (30.74, 37.26)      # goal-mouth y in metres (posts); z in source units, crossbar ~ 38
GOAL_Z = 38.0


def _templates():
    return json.loads((pos.ROOT / "config" / "position_templates.json").read_text(encoding="utf-8"))


def unit_for(pid: int, season: str | None = None):
    U = pd.read_parquet(pos.OUT / "units.parquet")
    u = U[(U.player_id == pid) & U.peer]
    if season:
        u = u[u.season == season]
    else:
        for s in SEASON_PREF:
            if (u.season == s).any():
                u = u[u.season == s]
                break
    return None if u.empty else u.sort_values("minutes").iloc[-1]


def card_data(pid: int, season: str | None = None) -> dict | None:
    u = unit_for(pid, season)
    if u is None:
        return None
    T = pd.read_parquet(pos.OUT / "player_season_metrics.parquet")
    row = T[(T.season == u.season) & (T.player_id == pid) & (T.team_id == u.team_id)].iloc[0]
    tp = _templates()["groups"][u.group]
    panel = []
    for m in tp["panel"]:
        k = m["metric"]
        panel.append({"metric": k, "label": m["label"], "value": None if pd.isna(row[k]) else float(row[k]),
                      "percentile": None if pd.isna(row[f"{k}_pct"]) else float(row[f"{k}_pct"]), "direction": m["direction"],
                      "reliability": m["reliability"], "reliability_label": m["reliability_label"]})
    peers = int(((T.season == u.season) & (T.group == u.group) & T.peer).sum())
    ages = pd.read_parquet(pos.ROOT / "data" / "scouting" / "player_ages.parquet") if (pos.ROOT / "data" / "scouting" / "player_ages.parquet").exists() else None
    age = None if ages is None or (ages.player_id == pid).sum() == 0 else int(ages[ages.player_id == pid].age.iloc[0])
    return {"player_id": int(pid), "name": u.player_name, "team": u.team, "team_id": int(u.team_id), "season": u.season,
            "group": u.group, "roles_v1_role": None if pd.isna(u.roles_v1_role) else int(u.roles_v1_role),
            "minutes": float(u.minutes), "age": age, "peers": peers, "panel": panel, "more": tp["more"],
            "label": u.label, "maps": maps_for(pid, u)}


def maps_for(pid, u) -> dict:
    """Points for the position maps (metres, attacking left to right)."""
    C = pd.read_parquet(pos.OUT / "player_match_counts.parquet", columns=["season", "match_id", "player_id", "team_id"])
    mids = set(C[(C.season == u.season) & (C.player_id == pid) & (C.team_id == u.team_id)].match_id)
    ev = pd.read_parquet(pos.ROOT / "data" / "clean" / "events_all.parquet",
                         columns=["match_id", "event_uid", "player_id", "team_id", "type", "outcome", "x_m", "y_m", "end_x_m", "end_y_m",
                                  "qualifiers", "minute"], filters=[("match_id", "in", list(mids))])
    me = ev[ev.player_id == pid]
    won = me.outcome == "Successful"
    out = {}
    g = u.group
    if g in ("CB", "FB", "DM/CM"):
        d = me[me.type.isin(["Tackle", "Interception", "BallRecovery", "Clearance"])]
        out["defensive"] = d[["type", "x_m", "y_m"]].to_dict("records")
        blk = me[(me.type == "Save") & pos.has_q(me.qualifiers, "OutfielderBlock")]
        out["defensive"] += [{"type": "Block", "x_m": x, "y_m": y} for x, y in zip(blk.x_m, blk.y_m)]
        out["aerials"] = me[me.type == "Aerial"].assign(won=won)[["x_m", "y_m", "won"]].to_dict("records")
        gd = me[me.type.isin(["Tackle", "Challenge"])]
        out["ground"] = gd.assign(won=gd.type == "Tackle")[["x_m", "y_m", "won"]].to_dict("records")
        out["dribbled_past"] = me[me.type == "Challenge"][["x_m", "y_m"]].to_dict("records")
    if g == "DM/CM":
        out["recoveries"] = me[me.type == "BallRecovery"][["x_m", "y_m"]].to_dict("records")
        p = me[(me.type == "Pass") & won].dropna(subset=["end_x_m"])
        pr = pos.progressive(p.x_m.values, p.y_m.values, p.end_x_m.values, p.end_y_m.values)
        out["prog_passes"] = p[pr][["x_m", "y_m", "end_x_m", "end_y_m"]].to_dict("records")
    if g in ("AM", "W", "ST"):
        xs = pd.read_parquet(pos.ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "player_id", "match_id", "x", "y",
                                                                                      "goal", "is_penalty", "assist_player_id", "assist_x"])
        xp = pd.read_parquet(pos.ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
        s = xs[xs.match_id.isin(mids)].merge(xp, on="event_uid")
        out["shots"] = s[(s.player_id == pid) & ~s.is_penalty][["x", "y", "xg", "goal"]].to_dict("records")
        kp = me[(me.type == "Pass") & pos.has_q(me.qualifiers, "KeyPass")].dropna(subset=["end_x_m"])
        a = kp.assign(assist=pos.has_q(kp.qualifiers, "IntentionalGoalAssist") | pos.has_q(kp.qualifiers, "GoalAssist"))
        out["chances"] = a[["x_m", "y_m", "end_x_m", "end_y_m", "assist"]].to_dict("records")
    if g == "GK":
        S = pd.read_parquet(pos.OUT / "shots_on_target.parquet").merge(pd.read_parquet(pos.OUT / "pred_PSxG.parquet"), on="event_uid")
        S = S[S.match_id.isin(mids) & (S.team_id != u.team_id)]
        pm = pos.player_matches()
        gks = pos.gk_on_pitch(pm[pm.match_id.isin(mids)])
        S = S.merge(ev[["event_uid", "minute"]], on="event_uid", how="left").assign(opp_id=u.team_id)
        S["gk"] = pos.assign_gk(S, gks, "opp_id")
        S = S[S.gk == pid]
        out["goal_mouth"] = S[["goal_mouth_y", "goal_mouth_z", "p_used", "y"]].rename(columns={"p_used": "psxg", "y": "goal"}).to_dict("records")
        out["claims"] = me[me.type.isin(["Claim", "Punch", "KeeperSweeper", "Smother"])].assign(won=won)[["type", "x_m", "y_m", "won"]].to_dict("records")
    return out


# ---------------------------------------------------------------------------------------------- rendering
def _pitch_ax(fig, rect, title, th):
    ax = fig.add_axes(rect)
    PT.draw_pitch(ax, "full", "horizontal", "light", lw=0.6, pad=1.0)
    ax.set_title(title, fontsize=8, color=th["ink"], loc="left", pad=3)
    return ax


def age_txt(d: dict) -> str:
    return f" · age {d['age']}" if d.get("age") else ""


def render_png(d: dict, path: Path) -> Path:
    from build_player_tables import data_version
    th, cols = style.THEMES["light"], style.palette("light")
    GOOD, BAD, NEU = cols[2], style.DIVERGING_POLES["under"], th["faint"]
    fig = style.figure((13.333, 8.6))
    fig.text(0.03, 0.955, d["name"], fontsize=19, fontweight="semibold", color=th["ink"], va="top")
    fig.text(0.03, 0.905, f"{d['team']} · {d['season']} ({d['label']}) · position group {d['group']} (listed positions, minutes-weighted)"
             f" · roles-v1 role {d['roles_v1_role'] if d['roles_v1_role'] else '–'} (not used for peers) · {d['minutes']:.0f} min"
             f"{age_txt(d)}", fontsize=9, color=th["muted"], va="top")
    # percentile bars
    fig.text(0.03, 0.85, f"Default {d['group']} panel: percentile among {d['peers']} {d['group']} players with 900+ minutes, {d['season']}",
             fontsize=10.5, fontweight="semibold", color=th["ink"])
    ax = fig.add_axes([0.25, 0.1, 0.2, 0.72])
    n = len(d["panel"])
    for i, m in enumerate(d["panel"]):
        c = GOOD if m["direction"] == "good" else BAD if m["direction"] == "bad" else NEU
        ax.barh(i, 100, color=th["grid"], height=0.6)
        if m["percentile"] is not None:
            ax.barh(i, m["percentile"], color=c, height=0.6)
        ax.scatter([100 * m["reliability"]], [i], marker="D", s=16, color=th["ink"], alpha=0.25, zorder=3, lw=0)
        v = "–" if m["value"] is None else (f"{m['value']:.2f}" if abs(m["value"]) < 100 else f"{m['value']:.0f}")
        ax.text(103, i, f"{'–' if m['percentile'] is None else round(m['percentile'])}", va="center", fontsize=8, color=th["ink"])
        lab = m["label"] if len(m["label"]) < 46 else m["label"][:44] + "…"
        fig.text(0.03, 0.1 + 0.72 * (1 - (i + 0.5) / n), f"{lab}\n{v}  ·  reliability {m['reliability']:.2f} ({m['reliability_label']})",
                 fontsize=7.2, color=th["ink"], va="center")
    ax.set_xlim(0, 112), ax.set_ylim(n - 0.5, -0.5), ax.axis("off")
    fig.text(0.03, 0.06, "Green = higher is good, red = higher is bad, grey = neutral; faint diamond = split-half reliability (x 100). "
             "Bars are percentiles within the position group.", fontsize=7.2, color=th["muted"])
    # maps
    mp, g = d["maps"], d["group"]
    R1, R2 = [0.5, 0.5, 0.46, 0.33], [0.5, 0.1, 0.46, 0.33]
    if g in ("CB", "FB", "DM/CM") and g != "DM/CM":
        a = _pitch_ax(fig, R1, "Defensive actions by type", th)
        tc = {"Tackle": cols[0], "Interception": cols[1], "BallRecovery": cols[2], "Clearance": cols[3], "Block": cols[6]}
        for t, c in tc.items():
            p = [r for r in mp["defensive"] if r["type"] == t]
            a.scatter([r["x_m"] for r in p], [r["y_m"] for r in p], s=7, color=c, alpha=0.7, lw=0, label=f"{t} ({len(p)})")
        a.legend(fontsize=6.3, loc="upper right", bbox_to_anchor=(1.0, -0.01), ncol=5, frameon=False)
        b = _pitch_ax(fig, R2, "Duels: aerial (circles) and ground (squares); won green, lost red; × = dribbled past", th)
        for r in mp["aerials"]:
            b.scatter(r["x_m"], r["y_m"], s=9, marker="o", color=GOOD if r["won"] else BAD, alpha=0.6, lw=0)
        for r in mp["ground"]:
            b.scatter(r["x_m"], r["y_m"], s=9, marker="s", color=GOOD if r["won"] else BAD, alpha=0.6, lw=0)
        for r in mp["dribbled_past"]:
            b.scatter(r["x_m"], r["y_m"], s=14, marker="x", color=th["ink"], alpha=0.55, lw=0.8)
    elif g == "DM/CM":
        a = _pitch_ax(fig, R1, f"Ball recoveries ({len(mp['recoveries'])})", th)
        a.scatter([r["x_m"] for r in mp["recoveries"]], [r["y_m"] for r in mp["recoveries"]], s=8, color=cols[2], alpha=0.65, lw=0)
        b = _pitch_ax(fig, R2, f"Progressive passes ({len(mp['prog_passes'])})", th)
        for r in mp["prog_passes"]:
            b.annotate("", (r["end_x_m"], r["end_y_m"]), (r["x_m"], r["y_m"]),
                       arrowprops=dict(arrowstyle="-|>", color=cols[0], lw=0.5, alpha=0.45, mutation_scale=5))
    elif g in ("AM", "W", "ST"):
        a = _pitch_ax(fig, R1, f"Shots (non-penalty): size = xG, filled = goal ({len(mp['shots'])} shots)", th)
        for r in mp["shots"]:
            a.scatter(r["x"], r["y"], s=8 + 260 * r["xg"], facecolor=GOOD if r["goal"] else "none", edgecolor=GOOD if r["goal"] else cols[0],
                      lw=0.7, alpha=0.75)
        b = _pitch_ax(fig, R2, f"Chances created: key passes ({len(mp['chances'])}); orange = assist", th)
        for r in mp["chances"]:
            b.annotate("", (r["end_x_m"], r["end_y_m"]), (r["x_m"], r["y_m"]),
                       arrowprops=dict(arrowstyle="-|>", color=cols[1] if r["assist"] else cols[0], lw=0.7, alpha=0.6, mutation_scale=6))
    elif g == "GK":
        a = fig.add_axes([0.52, 0.5, 0.42, 0.33])
        a.add_patch(Rectangle((GOAL_Y[0], 0), GOAL_Y[1] - GOAL_Y[0], GOAL_Z, fill=False, color=th["ink"], lw=1.6))
        for r in mp["goal_mouth"]:
            a.scatter(r["goal_mouth_y"], r["goal_mouth_z"], s=10 + 220 * r["psxg"], facecolor=BAD if r["goal"] else "none",
                      edgecolor=BAD if r["goal"] else cols[0], lw=0.7, alpha=0.75)
        a.set_xlim(GOAL_Y[0] - 0.8, GOAL_Y[1] + 0.8), a.set_ylim(-1, GOAL_Z + 6)
        a.set_aspect(2.44 / GOAL_Z)                    # 1 z unit = 2.44 m / 38 against 1 m across the goal
        a.axis("off")
        ng, ps = sum(r["goal"] for r in mp["goal_mouth"]), sum(r["psxg"] for r in mp["goal_mouth"])
        a.set_title(f"Shots on target faced, as seen from the keeper ({len(mp['goal_mouth'])}): size = PSxG (baseline), red = goal. "
                    f"PSxG {ps:.1f} vs {ng} goals", fontsize=8, color=th["ink"], loc="left")
        b = _pitch_ax(fig, [0.52, 0.1, 0.42, 0.33], "Claims (green won, red dropped), punches (orange),\nsweeper actions (blue), smothers (purple)", th)
        cmap = {"Punch": cols[1], "KeeperSweeper": cols[0], "Smother": cols[6]}
        for r in mp["claims"]:
            c = (GOOD if r["won"] else BAD) if r["type"] == "Claim" else cmap[r["type"]]
            b.scatter(r["x_m"], r["y_m"], s=12, color=c, alpha=0.7, lw=0)
        b.set_xlim(-2, 45)
    more = [m for m in d["more"] if m["flag"] == "LOW RELIABILITY"][:8]
    if more:
        import textwrap
        fig.text(0.03, 0.035, "\n".join(textwrap.wrap("More (low reliability, kept out of the panel): " +
                                                      "; ".join(m["label"].split(" (")[0] for m in more), 190)),
                 fontsize=6.6, color=th["muted"], va="top")
    return style.save(fig, path, style.footer_text(data_version(), MV, d["season"], d["peers"], f"{d['group']} peers"))


def slug(name):
    import unicodedata
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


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
            (pos.OUT / "cards").mkdir(exist_ok=True)
            (pos.OUT / "cards" / f"{slug(d['name'])}.json").write_text(json.dumps({k: v for k, v in d.items() if k != "maps"},
                                                                                  indent=1, ensure_ascii=False), encoding="utf-8")
            p = render_png(d, OUT / f"position_card_{slug(d['name'])}.png")
            plt.close("all")
            new.append((p, f"{d['name']} ({d['group']}, {d['season']}): position card, percentiles vs group peers and maps."))
            built.append(d["name"])
    (pos.OUT / "cards_built.json").write_text(json.dumps({"built": built, "skipped_player_ids": skipped}, indent=1, ensure_ascii=False),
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
