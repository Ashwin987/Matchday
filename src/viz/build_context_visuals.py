"""Team context visuals (reports/visuals/context/), added to the shared gallery and manifest.

    python src/viz/build_context_visuals.py [--no-open]          context-v1 visuals
    python src/viz/build_context_visuals.py --v11 [--no-open]    context-v1.1 visuals (added to the manifest)

Descriptive only (context-v1): style descriptors rebuilt from events, no model, so all three seasons are
shown. Season values pool every match (component sums, then the ratio), never a mean of match ratios.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import context_layer as cl  # noqa: E402
from viz import animate, interactive, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "context"
CV = cl.CONTEXT_VERSION
SEASONS = cl.SEASONS
LABELS = {
    "ppda": ("PPDA", "Opponent passes per pressing action in their own 60%. Lower = more intense press.", 1),
    "press_height_m": ("Pressing height (m)", "Mean distance from own goal line of tackles, interceptions and fouls.", 1),
    "press_share_att_third": ("Pressing actions in final third", "Share of pressing actions in the attacking third.", 3),
    "high_turnovers": ("High turnovers", "Regains starting within 40 m of the opponent's goal (count).", 0),
    "counterpress_regains": ("Regains within 5 s", "Regains within 5 s of losing the ball (count).", 0),
    "counterpress_rate": ("Counter-press rate", "Regains within 5 s per possession lost in open play.", 3),
    "block_height_m": ("Block height (m)", "Mean distance from own goal line of tackles, interceptions, clearances, blocks.", 1),
    "block_share_own_third": ("Defending in own third", "Share of those defensive actions in the own third.", 3),
    "possession_share": ("Possession share", "Share of the match's passes.", 3),
    "passes_per_possession": ("Passes per possession", "Passes / possessions.", 2),
    "seconds_per_possession": ("Seconds per possession", "Mean possession duration.", 1),
    "directness": ("Directness", "Net forward metres per metre passed (completed passes).", 3),
    "progression_speed_ms": ("Progression speed (m/s)", "Metres toward goal per second within possessions.", 2),
    "long_ball_share": ("Long-ball share", "Long balls / passes.", 3),
    "field_tilt": ("Field tilt", "Share of both teams' final-third touches that are ours.", 3),
    "attacks_left_share": ("Attacks down the left", "Share of final-third entries ending in the left lane.", 3),
    "attacks_centre_share": ("Attacks through the centre", "Share of final-third entries ending in the central lane.", 3),
    "attacks_right_share": ("Attacks down the right", "Share of final-third entries ending in the right lane.", 3),
    "crosses_per_entry": ("Crosses per entry", "Open-play crosses per final-third entry.", 3),
    "back_three_share": ("Back three (share of minutes)", "Minutes in a back three or five / minutes.", 3),
}


def season_values(tm: pd.DataFrame, keys=("season", "team"), sfx: str = "") -> pd.DataFrame:
    """Pooled descriptors per group: sum the components, then the ratio."""
    cols = [c + sfx for c in cl.COMPONENTS + ["opp_passes", "minutes"]]
    s = tm.groupby(list(keys))[cols].sum()
    out = cl.descriptor_values(s, sfx)
    out["matches"] = tm.groupby(list(keys)).size()
    return out


def short_season(s: str) -> str:
    return s[2:4] + "/" + s[5:7]


def build(open_browser=True) -> dict:
    with style.theme("light"):
        return _build(open_browser)


def _build(open_browser=True) -> dict:
    dv = cl.data_version()
    tm = pd.read_parquet(cl.OUT / "team_match_style.parquet")
    assert (tm.context_version == CV).all() and tm.data_version.nunique() == 1
    OUT.mkdir(parents=True, exist_ok=True)
    man = bv.Manifest(dv)
    th, cols = style.THEMES["light"], style.palette("light")
    sv = season_values(tm)
    n_all = len(tm)
    foot_all = style.footer_text(dv, CV, "2024-25 to 2026-27", n_all, "team-matches")
    scol = {s: cols[i] for i, s in enumerate(SEASONS)}

    # 1. style map: pressing (PPDA) vs directness, every team-season
    fig = style.figure("slide")
    ax = fig.add_axes([0.07, 0.1, 0.9, 0.78])
    d = sv.reset_index()
    for s in SEASONS:
        e = d[d.season == s]
        ax.scatter(e.ppda, e.directness, s=40 if s != "2026-27" else 28, color=scol[s], edgecolor=th["surface"], lw=1,
                   zorder=3, label=f"{s} ({'10 matches per team' if s == '2026-27' else '38 matches per team'})")
    ax.invert_xaxis()
    xmn, xmx = d.ppda.min(), d.ppda.max()
    ymn, ymx = d.directness.min(), d.directness.max()
    ax.set_xlim(xmx + 0.8, xmn - 0.8)
    ax.set_ylim(ymn - 0.012, ymx + 0.012)
    ax.axvline(d.ppda.median(), color=th["axis"], lw=0.9, ls="--", zorder=1)
    ax.axhline(d.directness.median(), color=th["axis"], lw=0.9, ls="--", zorder=1)
    for x_, y_, t_, ha in ((xmn - 0.6, ymx + 0.008, "presses more · plays more directly", "right"),
                           (xmx + 0.6, ymx + 0.008, "presses less · plays more directly", "left"),
                           (xmn - 0.6, ymn - 0.009, "presses more · patient build-up", "right"),
                           (xmx + 0.6, ymn - 0.009, "presses less · patient build-up", "left")):
        ax.text(x_, y_, t_, fontsize=8, color=th["faint"], ha=ha, va="center")
    style.place_labels(ax, d.ppda.tolist(), d.directness.tolist(),
                       [f"{t} {short_season(s)}" for t, s in zip(d.team, d.season)], fontsize=6.5)
    ax.set_xlabel("PPDA: opponent passes per pressing action in their own 60% (axis reversed: right = more intense press)")
    ax.set_ylabel("directness: net forward metres per metre passed")
    fig.text(0.07, 0.955, "Team style map: pressing vs directness, every team-season", fontsize=11.5,
             fontweight="semibold", color=th["ink"], va="center")
    fig.text(0.07, 0.917, "Dashed lines: medians of all 60 team-seasons. Labels: team and season (24/25 = 2024-25).",
             fontsize=8.5, color=th["muted"], va="center")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8)
    p = style.save(fig, OUT / "style_map.png", foot_all)
    man.add(p, "static", "context", CV, "Style map: PPDA vs directness for every team-season, labelled.", "2024-25 to 2026-27")

    # 2. small multiples: each team's descriptors across the seasons (z-scores within each season)
    show = ["possession_share", "ppda", "press_height_m", "block_height_m", "directness", "long_ball_share", "field_tilt",
            "crosses_per_entry"]
    z = sv[show].copy()
    for c in show:
        z[c] = sv.groupby(level="season")[c].transform(lambda v: (v - v.mean()) / v.std())
    z["ppda"] = -z["ppda"]                                   # so right = more pressing, like the other rows
    rowlab = ["possession share", "pressing intensity (−PPDA)", "pressing height", "block height", "directness",
              "long-ball share", "field tilt", "crosses per entry"]
    teams = sorted(sv.index.get_level_values("team").unique())
    nc = 5
    nr = int(np.ceil(len(teams) / nc))
    fig = style.figure((13.333, 2.15 * nr + 1.1))
    gs = fig.add_gridspec(nr, nc, left=0.13, right=0.99, top=1 - 0.95 / (2.15 * nr + 1.1), bottom=0.35 / (2.15 * nr + 1.1),
                          hspace=0.42, wspace=0.08)
    yy = np.arange(len(show))[::-1]
    for k, team in enumerate(teams):
        ax = fig.add_subplot(gs[k // nc, k % nc])
        ax.axvline(0, color=th["axis"], lw=0.9, zorder=1)
        rows = z.xs(team, level="team")
        for s in SEASONS:
            if s in rows.index:
                ax.scatter(rows.loc[s, show].values, yy, s=16, color=scol[s], edgecolor=th["surface"], lw=0.6, zorder=3)
        if len(rows) > 1:
            for j, c in enumerate(show):
                ax.plot(rows[c].values, [yy[j]] * len(rows), color=th["faint"], lw=0.8, zorder=2)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-0.7, len(show) - 0.3)
        ax.set_yticks(yy)
        ax.set_yticklabels(rowlab if k % nc == 0 else [], fontsize=7.5)
        ax.set_xticks([-2, 0, 2])
        ax.tick_params(labelsize=7)
        ax.set_title(f"{team} ({', '.join(short_season(s) for s in rows.index)})", fontsize=8.5, loc="left")
    fig.text(0.13, 1 - 0.3 / (2.15 * nr + 1.1), "Each team's style across the seasons: standard deviations from that season's "
             "league average (0 = average; right = more of it)", fontsize=11, fontweight="semibold", color=th["ink"])
    for i, s in enumerate(SEASONS):
        fig.text(0.13 + i * 0.09, 1 - 0.58 / (2.15 * nr + 1.1), f"● {s}", color=scol[s], fontsize=9)
    fig.text(0.13 + 3 * 0.09, 1 - 0.58 / (2.15 * nr + 1.1), "(2026-27: 10 matches per team; grey line joins a team's seasons)",
             color=th["muted"], fontsize=8.5)
    p = style.save(fig, OUT / "team_style_small_multiples.png", foot_all)
    man.add(p, "static", "context", CV, "Small multiples: each team's descriptors in each season, as league z-scores.",
            "2024-25 to 2026-27")

    # 3. descriptors by game state for the five most and least possession-heavy teams (pooled over all seasons)
    team_all = season_values(tm, keys=("team",))
    elig = team_all[team_all.matches >= 38].sort_values("possession_share", ascending=False)
    top, bottom = elig.index[:5].tolist(), elig.index[-5:].tolist()
    gs_vals = {s: season_values(tm, keys=("team",), sfx=f"_{s}") for s in cl.STATES}
    panel = [("possession_share", "possession share"), ("ppda", "PPDA (lower = more intense press)"),
             ("directness", "directness"), ("field_tilt", "field tilt")]
    fig = style.figure((13.333, 5.4))
    for j, (c, lab) in enumerate(panel):
        ax = fig.add_axes([0.045 + j * 0.243, 0.14, 0.138, 0.68])
        ends = {}
        for team in top + bottom:
            v = [gs_vals[s].loc[team, f"{c}_{s}"] for s in ("trailing", "level", "leading")]
            colr = cols[0] if team in top else cols[1]
            ax.plot([0, 1, 2], v, color=colr, lw=1.6, marker="o", ms=3.5, zorder=3)
            ends[team] = v[-1]
        names = list(ends)
        rng = max(ends.values()) - min(ends.values())
        lo_, hi_ = ax.get_ylim()
        pos = style.spread([ends[n] for n in names], (hi_ - lo_) * 0.05)
        for n, y_ in zip(names, pos):
            ax.text(2.2, y_, n, fontsize=6.6, va="center", color=th["ink"], clip_on=False)
            ax.plot([2.03, 2.18], [ends[n], y_], color=th["faint"], lw=0.6, clip_on=False)
        ax.set_ylim(min(lo_, min(pos)) , max(hi_, max(pos)))
        ax.set_xticks([0, 1, 2], ["trailing", "level", "leading"])
        ax.set_xlim(-0.2, 2.05)
        ax.set_title(lab, fontsize=9.5, loc="left")
        del rng
    fig.text(0.05, 0.93, "Style by game state: the five most (blue) and five least (orange) possession-heavy teams",
             fontsize=11, fontweight="semibold", color=th["ink"])
    fig.text(0.05, 0.885, "Pooled over every match in the data (teams with 38+ matches). Values pool all events in that "
             "state.", fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "game_state_possession_extremes.png", foot_all)
    man.add(p, "static", "context", CV, "Descriptors by game state for the 5 most and 5 least possession-heavy teams.",
            "2024-25 to 2026-27")

    # 4. interactive team style explorer
    desc = list(cl.DESCRIPTORS)
    lk_teams = sorted(set(tm.team))
    tix = {t: i for i, t in enumerate(lk_teams)}
    six = {s: i for i, s in enumerate(SEASONS)}
    ts, ts_index = [], {}
    pct = sv[desc].groupby(level="season").rank(pct=False)
    nteams = sv.groupby(level="season").size()
    for (s, t), r in sv.iterrows():
        n = nteams[s]
        ts_index[(s, t)] = len(ts)
        ts.append({"t": tix[t], "s": six[s], "n": int(r.matches),
                   "v": [None if pd.isna(r[c]) else round(float(r[c]), 4) for c in desc],
                   "pct": [None if pd.isna(pct.loc[(s, t), c]) else round(100 * (pct.loc[(s, t), c] - 1) / (n - 1), 1)
                           for c in desc]})
    t2 = tm.sort_values(["season", "team", "date", "match_id"])
    score = {}
    mt = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "home_score", "away_score"])
    hs = mt.set_index("match_id")
    for r in t2.itertuples():
        h = hs.loc[r.match_id]
        gf, ga = (h.home_score, h.away_score) if r.home else (h.away_score, h.home_score)
        score[(r.match_id, r.team_id)] = f"{'W' if gf > ga else 'L' if gf < ga else 'D'} {gf}-{ga}"
    m = {"ts": [ts_index[(s, t)] for s, t in zip(t2.season, t2.team)], "date": t2.date.tolist(),
         "opp": [tix[o] for o in t2.opponent], "home": t2.home.astype(int).tolist(),
         "score": [score[(a, b)] for a, b in zip(t2.match_id, t2.team_id)],
         "v": [[None if pd.isna(x) else round(float(x), 4) for x in t2[c]] for c in desc]}
    med = {six[s]: [None if pd.isna(x) else round(float(x), 4) for x in tm[tm.season == s][desc].median()] for s in SEASONS}
    start = sv.loc["2025-26"].possession_share.idxmax()
    data = {"lk": {"teams": lk_teams, "seasons": SEASONS},
            "desc": [{"key": c, "label": LABELS[c][0], "family": cl.DESCRIPTORS[c][0], "note": LABELS[c][1],
                      "dec": LABELS[c][2]} for c in desc],
            "ts": ts, "m": m, "med": med, "start": {"t": tix[start], "s": six["2025-26"]}}
    p = interactive.team_style_explorer(OUT / "team_style_explorer.html", data, foot_all, "Team style explorer (context-v1)",
                                        "Pick a team and season: every style descriptor with its league percentile, and any "
                                        "descriptor match by match with the opponent on hover. Descriptive, from events.")
    man.add(p, "interactive", "context", CV, "Team style explorer: descriptors with league percentiles, match-by-match lines.",
            "2024-25 to 2026-27")

    # 5. animated: the team-season whose pressing changed most within the season
    pick = pressing_change(tm, sv)
    best = pick.iloc[0]
    e = tm[(tm.season == best.season) & (tm.team == best.team)].sort_values(["date", "match_id"])
    lg = tm[tm.season == best.season]
    roll = lambda v: pd.Series(v).rolling(5, min_periods=1).mean().values  # noqa: E731
    panels = [{"ylabel": "pressing height (m)", "y": e.press_height_m.values, "smooth": roll(e.press_height_m.values),
               "ref": (float(lg.press_height_m.median()), "league median"), "fmt": "{:.1f} m"},
              {"ylabel": "PPDA (axis reversed:\nup = more intense)", "y": e.ppda.values, "smooth": roll(e.ppda.values),
               "ref": (float(lg.ppda.median()), "league median"), "invert": True, "fmt": "{:.1f}"}]
    labs = [f"Match {k + 1} · {dt} · {'v' if h else 'at'} {o}" for k, (dt, h, o) in enumerate(zip(e.date, e.home, e.opponent))]
    stem = OUT / "pressing_through_season"
    why = (f"{best.team} {best.season}: largest within-season change in pressing (first 10 vs last 10 matches: height "
           f"{best.h_first:.1f} → {best.h_last:.1f} m, PPDA {best.p_first:.1f} → {best.p_last:.1f})")
    paths = animate.panels_reveal(panels, stem, style.footer_text(dv, CV, best.season, len(e), "team-matches"),
                                  f"{best.team}, {best.season}: pressing height and PPDA, match by match (line = 5-match mean)",
                                  "match (date order)", labels=labs)
    for q in paths:
        man.add(q, "animated", "context", CV, f"Pressing through a season. {why} ({q.suffix[1:].upper()}).", best.season)
    pick.to_csv(cl.OUT / "pressing_change_ranking.csv", index=False)

    man.keep_other_sections(("context",))
    man.write()
    gallery = bv.write_gallery(man, dv, CV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    rows = [r for r in man.rows if r["section"] == "context"]
    return {"files": [r["file"] for r in rows], "pick": pick.head(5).to_dict("records"), "gallery": str(gallery)}


def build_v11(open_browser=False) -> dict:
    """Block and line visuals (context-v1.2: no deprecated measure is drawn), added to the existing manifest and
    gallery; v1 visuals are left as they are."""
    with style.theme("light"):
        return _build_v11(open_browser)


def _build_v11(open_browser=False) -> dict:
    import csv
    import context_v11 as v11
    dv = cl.data_version()
    import context_v12 as v12
    t = pd.read_parquet(cl.OUT / "team_match_style_v1_2.parquet")
    rec = pd.read_parquet(cl.OUT / "opponent_receptions_v1_1.parquet")
    w = json.loads((cl.OUT / "mix_weights_v1_1.json").read_text())["weights"]
    ps = v11.pooled_season(t, w)
    ps["offside_trap_usage"] = t.groupby(["season", "team"]).offside_trap_usage.sum()
    ps = ps.reset_index()
    th, cols = style.THEMES["light"], style.palette("light")
    scol = {s: cols[i] for i, s in enumerate(SEASONS)}
    MV = v12.V12
    new = []

    # 1. offside-trap usage (offsides against per match) vs mix-adjusted block height, every team-season, labelled.
    #    The v1.1 offside line (where offside passes were aimed) is deprecated in context-v1.2 and not drawn.
    ps["trap_per_match"] = ps.offside_trap_usage / ps.matches
    foot = style.footer_text(dv, MV, "2024-25 to 2026-27", len(t), "team-matches")
    fig = style.figure("slide")
    ax = fig.add_axes([0.07, 0.1, 0.9, 0.78])
    for s in SEASONS:
        e = ps[ps.season == s]
        ax.scatter(e.block_height_mix_m, e.trap_per_match, s=40 if s != "2026-27" else 28, color=scol[s],
                   edgecolor=th["surface"], lw=1, zorder=3,
                   label=f"{s} ({'10' if s == '2026-27' else '38'} matches per team)")
    ax.axvline(ps.block_height_mix_m.median(), color=th["axis"], lw=0.9, ls="--", zorder=1)
    ax.axhline(ps.trap_per_match.median(), color=th["axis"], lw=0.9, ls="--", zorder=1)
    pad_x = (ps.block_height_mix_m.max() - ps.block_height_mix_m.min()) * 0.06
    pad_y = (ps.trap_per_match.max() - ps.trap_per_match.min()) * 0.06
    ax.set_xlim(ps.block_height_mix_m.min() - pad_x, ps.block_height_mix_m.max() + pad_x)
    ax.set_ylim(ps.trap_per_match.min() - pad_y, ps.trap_per_match.max() + pad_y)
    style.place_labels(ax, ps.block_height_mix_m.tolist(), ps.trap_per_match.tolist(),
                       [f"{a} {short_season(s)}" for a, s in zip(ps.team, ps.season)], fontsize=6.5)
    ax.set_xlabel("mix-adjusted block height (m from own goal line): defensive-action heights at the league action mix")
    ax.set_ylabel("offside-trap usage: opponents caught offside per match")
    ax.legend(loc="upper center", fontsize=8)
    fig.text(0.07, 0.955, "Offside-trap usage vs block height, every team-season", fontsize=11.5,
             fontweight="semibold", color=th["ink"], va="center")
    fig.text(0.07, 0.917, "Season values pool every match. Dashed lines: medians. 2026-27 has 10 matches per team: read "
             "with care.", fontsize=8.5, color=th["muted"], va="center")
    p = style.save(fig, OUT / "offside_trap_usage_vs_block_height.png", foot)
    new.append((p, "static", "Offside-trap usage (opponents caught offside per match) vs mix-adjusted block height, "
                "every team-season, labelled.", "2024-25 to 2026-27"))

    # 2. heatmap of opponent receptions: the 3 highest and 3 deepest blocks of 2025-26 (mix-adjusted, pooled)
    s25 = ps[ps.season == "2025-26"].sort_values("block_height_mix_m", ascending=False)
    picks = [(r.team, "high block") for r in s25.head(3).itertuples()] + [(r.team, "deep block") for r in s25.tail(3).itertuples()]
    ids = t[t.season == "2025-26"].drop_duplicates("team").set_index("team").team_id
    r25 = rec[rec.season == "2025-26"]
    bx, by = np.linspace(0, 105, 22), np.linspace(0, 68, 15)
    grids = {}
    for team, _ in picks:
        e = r25[r25.team_id == ids[team]]
        h, _, _ = np.histogram2d(e.x, e.y, bins=[bx, by])
        grids[team] = (h / len(e) * 100, len(e))
    vmax = max(g[0].max() for g in grids.values())
    from viz import pitch as P
    fig = style.figure((13.333, 7.4))
    cmap = style.seq_cmap("light")
    for k, (team, kind) in enumerate(picks):
        ax = fig.add_axes([0.02 + (k % 3) * 0.325, 0.46 - (k // 3) * 0.43, 0.3, 0.33])
        P.draw_pitch(ax, "full", "horizontal", "light")
        g, n = grids[team]
        ax.imshow(g.T, origin="lower", extent=[0, 105, 0, 68], cmap=cmap, vmin=0, vmax=vmax, alpha=0.9, zorder=1,
                  aspect="auto")
        row = s25[s25.team == team].iloc[0]
        ax.axvline(row.block_height_mix_m, color=cols[1], lw=1.6, zorder=3)
        ax.axvline(row.block_height_mix_m - v11.BEHIND_M, color=th["ink"], lw=1.2, ls="--", zorder=3)
        ax.set_title(f"{team} ({kind})\nblock {row.block_height_mix_m:.1f} m · {row.trap_per_match:.1f} offsides against "
                     f"per match · {row.recv_share_behind_block:.0%} received >5 m behind the block", fontsize=8.2, loc="left")
        im = ax.images[-1]
        ax.text(1, -4, f"{n:,} opponent receptions · own goal on the left", fontsize=7, color=th["muted"])
    cax = fig.add_axes([0.74, 0.872, 0.22, 0.011])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("% of opponent receptions per cell", fontsize=7.5)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=7)
    fig.text(0.02, 0.955, "Where opponents received the ball, 2025-26: the three highest and three deepest blocks",
             fontsize=11.5, fontweight="semibold", color=th["ink"], va="center")
    fig.text(0.02, 0.918, "Defending team's frame (own goal at x = 0, left). Colour = share of the team's opponent receptions "
             "in each 5 m cell (same scale in all panels). Orange: mix-adjusted block height; dashed: 5 m behind it.",
             fontsize=8.5, color=th["muted"], va="center")
    p = style.save(fig, OUT / "opponent_receptions_high_vs_deep.png",
                   style.footer_text(dv, MV, "2025-26", int(sum(g[1] for g in grids.values())), "receptions"))
    new.append((p, "static", "Heatmaps of opponent receptions against the 3 highest and 3 deepest blocks of 2025-26.",
                "2025-26"))
    retired = {"context/offside_line_vs_block_height.png"}      # drew the deprecated v1.1 offside line

    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = list(csv.DictReader(fh))
    names = {Path(p).relative_to(bv.OUT).as_posix() for p, *_ in new}
    for p, kind, cap, season in new:
        man.add(p, kind, "context", MV, cap, season)
    man.rows = [r for r in old if r["file"] not in names | retired] + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    return {"files": sorted(names), "picks": picks}


def pressing_change(tm: pd.DataFrame, sv: pd.DataFrame) -> pd.DataFrame:
    """Full seasons only: change between the first 10 and last 10 matches in pressing height and PPDA, each in
    units of the league's spread of team-season values that season; ranked by the sum."""
    rows = []
    for (s, t), e in tm[tm.season.isin(cl.DEV)].sort_values(["date", "match_id"]).groupby(["season", "team"]):
        a, b = e.head(10), e.tail(10)
        pool = lambda x: cl.descriptor_values(x[[c for c in cl.COMPONENTS + ["opp_passes", "minutes"]]].sum().to_frame().T)  # noqa: E731
        pa, pb = pool(a).iloc[0], pool(b).iloc[0]
        sd_h = sv.loc[s].press_height_m.std()
        sd_p = sv.loc[s].ppda.std()
        rows.append({"season": s, "team": t, "h_first": pa.press_height_m, "h_last": pb.press_height_m,
                     "p_first": pa.ppda, "p_last": pb.ppda,
                     "score": abs(pb.press_height_m - pa.press_height_m) / sd_h + abs(pb.ppda - pa.ppda) / sd_p})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    if "--v11" in sys.argv:                       # context-v1.1 visuals only
        res = build_v11(open_browser="--no-open" not in sys.argv)
    else:
        res = build(open_browser="--no-open" not in sys.argv)
    print(json.dumps(res, indent=1, default=str))
