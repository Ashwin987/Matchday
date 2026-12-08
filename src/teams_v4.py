"""v4 Part C data: Teams & styles (style map, clusters, team pages, manager changes). Descriptive; reads saved outputs only.

    python src/teams_v4.py

Writes data/teams_v4/styles.json, team_pages.json, manager_changes.json, players_panel.json. Rules: config/game_state_v1.json
[rules].style_display and .manager_changes (axis names from loadings by the theme dictionary; cluster names from the cluster
centres by fixed thresholds; manager-change windows of up to 10 matches either side, plain words for shifts >= 0.25 SD).
Nothing here changes a frozen output: clusters and axes are the style-ratings-v1 ones, read as saved.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state as gs  # noqa: E402
import game_state_teams as gt  # noqa: E402

ROOT = gs.ROOT
OUT = gt.OUT
CTX = gs.cl.OUT
AXES = ["axis1", "axis2", "axis3", "axis4", "axis5"]
SEASONS = ["2024-25", "2025-26", "2026-27"]
PANEL = ["shots_p90", "npxg_for_p90", "npxg_per_shot", "npxg_against_p90", "possession_share", "block_height_m", "directness"]
MGR_METRICS = AXES + ["possession_share", "directness", "long_ball_share", "log_ppda", "press_height_m", "block_height_mix_m", "field_tilt"]
# plain words for manager-change shifts: (more-word, less-word, unit-format)
WORDS = {
    "axis1": ("more possession-based", "more direct", None), "axis2": ("defended higher up", "defended deeper", None),
    "axis3": ("conceded more space deep", "conceded less space deep", None), "axis4": ("attacked more down the left", "attacked more down the right", None),
    "axis5": ("more vertical", "more patient", None),
    "possession_share": ("more of the ball", "less of the ball", ("pts", 100)), "directness": ("more direct passing", "less direct passing", None),
    "long_ball_share": ("more long balls", "fewer long balls", ("pts", 100)), "log_ppda": ("pressed less intensely", "pressed more intensely", None),
    "press_height_m": ("pressed {v} m higher", "pressed {v} m lower", ("m", 1)), "block_height_mix_m": ("block {v} m higher", "block {v} m deeper", ("m", 1)),
    "field_tilt": ("more territory", "less territory", ("pts", 100)),
}
PLAIN = {"axis1": "Possession ↔ direct", "axis2": "Defensive height", "axis3": "Space conceded deep", "axis4": "Left ↔ right",
         "axis5": "Vertical ↔ patient", "possession_share": "Possession share", "directness": "Directness", "long_ball_share": "Long-ball share",
         "log_ppda": "Pressing intensity (lower = more intense)", "press_height_m": "Pressing height (m)", "block_height_mix_m": "Block height (m)",
         "field_tilt": "Field tilt"}


def rules() -> dict:
    return gs.config()


def clean(o):
    if isinstance(o, dict):
        out = {str(k): clean(v) for k, v in o.items()}
        return {k: v for k, v in out.items() if v is not None}      # undefined values (e.g. npxG per shot with no shots) are left out, never null
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(clean(obj), ensure_ascii=False, indent=None, separators=(",", ":")) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------- axis names (from loadings)
def axis_names(R: dict) -> dict:
    load = pd.read_parquet(CTX / "style_axes_loadings.parquet").set_index("descriptor")
    theme = R["style_display"]["theme_dictionary"]
    out = {}
    for a in AXES:
        col = load[a]
        poles = {}
        for sign, lab in ((1, "pos"), (-1, "neg")):
            sel = col[(sign * col) >= 0.5]
            sums = {}
            for d, v in sel.items():
                if d in theme:
                    sums[theme[d]] = sums.get(theme[d], 0.0) + abs(v)
            ranked = sorted(sums.items(), key=lambda kv: -kv[1])
            poles[lab] = {"theme": ranked[0][0] if ranked else None, "themes": ranked,
                          "descriptors": {d: round(float(v), 2) for d, v in sel.items()}}
        pos, neg = poles["pos"]["theme"], poles["neg"]["theme"]
        used = {v["poles"]["pos"]["theme"] for v in out.values()} | {v["poles"]["neg"]["theme"] for v in out.values()}
        if pos and neg and pos != neg:
            name, rule = f"{pos.capitalize()} ↔ {neg}", "registered rule"
        else:
            # post-hoc labelling fallback (v4): one theme on both poles, or an empty pole -> "More ↔ less <theme>"; if that theme
            # already names an earlier axis, the top descriptors are added. Labels only; no number changes.
            th = pos or neg
            name = f"More ↔ less {th}"
            if th in used:
                top = sorted(poles["pos"]["descriptors"].items(), key=lambda kv: -abs(kv[1]))[:2]
                name += " (" + ", ".join(d.replace("_ms", "").replace("_m", "").replace("_", " ") for d, _ in top) + ")"
            rule = "fallback (post-hoc labelling)"
        out[a] = {"name": name, "poles": poles, "rule": rule}
    return out


# --------------------------------------------------------------------------------------------- clusters
def cluster_name(c: dict) -> tuple[str, str]:
    a1, a2, a5 = c["axis1"], c["axis2"], c["axis5"]
    w = []
    if a1 >= 0.25:
        w.append("possession")
    elif a1 <= -0.25:
        w.append("direct")
    if a2 >= 0.25:
        w.append("high")
    elif a2 <= -0.25:
        w.append("deep")
    if a5 >= 0.25:
        w.append("vertical")
    elif a5 <= -0.25:
        w.append("patient")
    name = (", ".join(w) + " side").capitalize() if w else "Balanced side"
    bits = []
    bits.append("keep the ball and build through passes" if a1 >= 0.25 else "go forward quickly with longer passes" if a1 <= -0.25 else "mix short build-up with direct play")
    bits.append("defend with a high block" if a2 >= 0.25 else "defend in a deeper block" if a2 <= -0.25 else "defend at a middling height")
    if a5 >= 0.25:
        bits.append("attack vertically")
    elif a5 <= -0.25:
        bits.append("attack patiently")
    desc = f"Teams that {', '.join(bits[:-1])} and {bits[-1]}." if len(bits) > 1 else f"Teams that {bits[0]}."
    return name, desc


def points_frame() -> pd.DataFrame:
    mt = pd.read_parquet(gs.cl.CLEAN / "matches_all.parquet", columns=["match_id", "season", "home_team_id", "away_team_id", "home_score", "away_score"])
    mt["season"] = mt.season.map(gs.cl.season_f)
    a = pd.DataFrame({"match_id": mt.match_id, "season": mt.season, "team_id": mt.home_team_id,
                      "points": np.select([mt.home_score > mt.away_score, mt.home_score == mt.away_score], [3, 1], 0)})
    b = pd.DataFrame({"match_id": mt.match_id, "season": mt.season, "team_id": mt.away_team_id,
                      "points": np.select([mt.away_score > mt.home_score, mt.home_score == mt.away_score], [3, 1], 0)})
    return pd.concat([a, b], ignore_index=True)


def styles(R: dict, names: pd.Series) -> dict:
    meta = json.loads((CTX / "style_axes_meta.json").read_text(encoding="utf-8"))
    load = pd.read_parquet(CTX / "style_axes_loadings.parquet")
    an = axis_names(R)
    arc = pd.read_parquet(CTX / "archetypes.parquet")
    adj = pd.read_parquet(OUT / "score_adjust_team_season.parquet")
    ts = pd.read_parquet(OUT / "by_state_team_season.parquet")
    allm = ts[ts.state == "all"].set_index(["season", "team"])
    pts = points_frame()
    ppg = pts.groupby(["season", "team_id"]).points.mean()
    tid = {v: k for k, v in names.items()}
    clusters = []
    lg = allm.mean(numeric_only=True)
    for k, c in sorted(meta["archetype_means"].items(), key=lambda kv: int(kv[0])):
        nm, desc = cluster_name(c)
        mem = arc[arc.archetype == int(k)]
        mm = allm.reindex(pd.MultiIndex.from_frame(mem[["season", "team"]]))
        typical = {m: {"cluster": float(mm[m].mean()), "league": float(lg[m]), "diff": float(mm[m].mean() - lg[m])}
                   for m in ["shots_p90", "npxg_for_p90", "npxg_against_p90", "shots_against_p90", "npxg_per_shot", "possession_share",
                             "block_height_m", "ppda", "directness", "field_tilt"]}
        p = [ppg.get((r.season, tid.get(r.team)), np.nan) for r in mem.itertuples()]
        npxgd = (mm.npxg_for_p90 - mm.npxg_against_p90).mean()
        clusters.append({"id": int(k), "name": nm, "description": desc, "centre": c,
                         "members": {s: sorted(mem[mem.season == s].team.tolist()) for s in SEASONS},
                         "n_development": int(mem.season.isin(["2024-25", "2025-26"]).sum()), "mean_fit": float(mem.prob.mean()),
                         "ppg": float(np.nanmean(p)), "npxg_diff_p90": float(npxgd), "typical": typical})
    cname = {c["id"]: c["name"] for c in clusters}
    pts_rows = []
    for r in adj.itertuples():
        pts_rows.append({"team": r.team, "team_id": int(r.team_id), "season": r.season, "cluster": int(r.archetype), "cluster_name": cname[int(r.archetype)],
                         "fit": float(r.prob), "x": float(r.axis1), "y": float(r.axis2), "x_adj": float(r.axis1_adj), "y_adj": float(r.axis2_adj),
                         "partial": r.season == "2026-27"})
    loadings = load[["descriptor"] + AXES].to_dict("records")
    fitstats = {"n_clusters": meta["n_archetypes"], "bic": meta["bic"], "gmm": meta["gmm"],
                "variance_explained": dict(zip(AXES, meta["variance_explained"])),
                "sizes_development": {c["name"]: c["n_development"] for c in clusters}, "mean_fit": {c["name"]: c["mean_fit"] for c in clusters}}
    return {"axis_names": an, "map_axes": R["style_display"]["map_axes"], "clusters": clusters, "points": pts_rows,
            "loadings": loadings, "fit_stats": fitstats}


# --------------------------------------------------------------------------------------------- team pages
def team_pages(names: pd.Series, S: dict) -> dict:
    ts = pd.read_parquet(OUT / "by_state_team_season.parquet")
    lg = pd.read_csv(OUT / "by_state_league.csv").drop_duplicates("state").set_index("state")   # "drawing" is listed for both groupings
    rt = pd.read_parquet(OUT / "regression_team.parquet")
    gm = pd.read_csv(OUT / "game_management.csv")
    ms = pd.read_csv(gs.OUT / "minutes_by_state_team_season.csv")
    pre = pd.read_parquet(CTX / "style_ratings_prematch.parquet")
    kal = pd.read_parquet(OUT / "score_adjust_kalman.parquet")
    mg = pd.read_parquet(CTX / "manager_by_match.parquet")
    pt = {(p["season"], p["team_id"]): p for p in S["points"]}
    bh = pre[pre.metric == "block_height_mix_m"]
    out = {}
    for (season, team_id), g in ts[ts.state_level == "display"].groupby(["season", "team_id"]):
        team = names[team_id]
        st = {}
        for s in gt.STATES3:
            r = g[g.state == s]
            st[s] = {m: (float(r[m].iloc[0]) if len(r) else None) for m in PANEL + ["minutes", "ppda", "field_tilt", "npxg_share", "big_chances_for_p90"]}
        league = {s: {m: float(lg.loc[s, m]) for m in PANEL + ["ppda", "field_tilt", "npxg_share"]} for s in gt.STATES3}
        con = {}
        for m in PANEL:
            x = rt[(rt.metric == m) & (rt.season == season) & (rt.team_id == team_id)]
            con[m] = {c: {"diff": float(y.diff), "lo90": float(y.lo90), "hi90": float(y.hi90)} for c, y in zip(x.contrast, x.itertuples())}
        gmr = gm[(gm.season == season) & (gm.team_id == team_id)]
        gmd = gmr.iloc[0].to_dict() if len(gmr) else {}
        msr = ms[(ms.season == season) & (ms.team_id == team_id)].iloc[0]
        series = {}
        for a in AXES:
            p = pre[(pre.metric == a) & (pre.season == season) & (pre.team_id == team_id)].sort_values(["date", "match_id"])
            k = kal[(kal.metric == a) & (kal.season == season) & (kal.team_id == team_id)].set_index("match_id")
            series[a] = [{"date": r.date, "opponent": r.opponent, "home": bool(r.home), "raw": [float(r.a_mean), float(r.a_sd), float(r.observed)],
                          "adj": [float(k.a_mean.get(r.match_id, np.nan)), float(k.a_sd.get(r.match_id, np.nan)), float(k.observed.get(r.match_id, np.nan))]}
                         for r in p.itertuples()]
        g_mg = mg[(mg.season == season) & (mg.team_id == team_id)].sort_values(["date", "match_id"])
        spells, prev = [], None
        for r in g_mg.itertuples():
            if r.manager != prev:
                spells.append({"manager": r.manager, "start": r.date, "matches": 0})
                prev = r.manager
            spells[-1]["matches"] += 1
            spells[-1]["end"] = r.date
        b = bh[bh.season == season]
        lgb = b.groupby("team_id")["observed"].mean()
        p = pt.get((season, int(team_id)))
        out[f"{season}|{int(team_id)}"] = {
            "team": team, "team_id": int(team_id), "season": season, "partial": season == "2026-27",
            "cluster": {"id": p["cluster"], "name": p["cluster_name"], "fit": p["fit"]} if p else None,
            "states": st, "league": league, "contrasts": con,
            "minutes": {"leading": float(msr.minutes_leading), "drawing": float(msr.minutes_drawing), "trailing": float(msr.minutes_trailing),
                        "share_leading": float(msr.share_leading), "share_drawing": float(msr.share_drawing), "share_trailing": float(msr.share_trailing)},
            "game_management": {k: gmd.get(k) for k in ["minutes_leading_by_1", "npxg_conceded_p90_leading_by_1", "expected_p90", "vs_expected_p90",
                                                       "matches_trailed", "points_from_losing_positions", "matches_led", "points_dropped_from_winning_positions"]},
            "series": series, "spells": spells,
            "block_height": {"team": float(lgb.get(team_id, np.nan)), "league_min": float(lgb.min()), "league_max": float(lgb.max()), "league_mean": float(lgb.mean())},
        }
    # each team's clusters by season
    by_team = {}
    for p in S["points"]:
        by_team.setdefault(p["team_id"], []).append({"season": p["season"], "cluster": p["cluster_name"], "fit": p["fit"]})
    return {"pages": out, "clusters_by_team": by_team}


# --------------------------------------------------------------------------------------------- manager changes
def plain_shift(m: str, d: float, sd: float) -> str | None:
    if not np.isfinite(d) or abs(d) < 0.25 * sd:
        return None
    up, down, u = WORDS[m]
    w = up if d > 0 else down
    if u and "{v}" in w:
        return w.format(v=f"{abs(d) * u[1]:.0f}")
    if u and u[0] == "pts":
        return f"{w} ({abs(d) * u[1]:.0f} pts)"
    return w


def manager_changes(R: dict, names: pd.Series) -> dict:
    ev = pd.read_csv(ROOT / "data" / "system_fit_v2" / "manager_events.csv", encoding="utf-8")
    pre = pd.read_parquet(CTX / "style_ratings_prematch.parquet")
    kal = pd.read_parquet(OUT / "score_adjust_kalman.parquet")
    settings = json.loads((CTX / "style_ratings_v1" / "settings.json").read_text(encoding="utf-8"))
    mg = pd.read_parquet(CTX / "manager_by_match.parquet")
    cells = pd.read_parquet(gs.OUT / "team_match_cells.parquet")
    pm = cells.groupby(["match_id", "team_id", "state3"])[["minutes"]].sum().unstack("state3", fill_value=0.0)
    pm.columns = [c[1] for c in pm.columns]
    tot = cells.groupby(["match_id", "team_id"])[["minutes", "np_shots", "npxg", "np_shots_against", "npxg_against"]].sum()
    pts = points_frame().set_index(["match_id", "team_id"]).points
    W = 10
    out = []
    for e in ev.itertuples():
        g = mg[(mg.season == e.season) & (mg.team_id == e.team_id)].sort_values(["date", "match_id"]).reset_index(drop=True)
        b0 = e.break_idx
        bef = g.iloc[max(0, b0 - min(W, e.n_before)):b0]
        aft = g.iloc[b0:b0 + min(W, e.n_after)]
        rec = {"season": e.season, "team": e.team, "team_id": int(e.team_id), "before_manager": e.before_manager, "after_manager": e.after_manager,
               "change_date": aft.date.iloc[0], "n_before": int(len(bef)), "n_after": int(len(aft)), "style": {}, "style_adjusted": {}, "shifts": []}
        for src, key in ((pre, "style"), (kal, "style_adjusted")):
            for m in (MGR_METRICS if key == "style" else AXES):
                x = src[(src.metric == m) & (src.team_id == e.team_id) & (src.season == e.season)].set_index("match_id")
                vb, va = x.reindex(bef.match_id), x.reindex(aft.match_id)
                mb, ma = vb.a_mean.mean(), va.a_mean.mean()
                sb = np.sqrt((vb.a_sd ** 2).mean() / len(vb))
                sa = np.sqrt((va.a_sd ** 2).mean() / len(va))
                rec[key][m] = {"before": mb, "before_lo90": mb - 1.645 * sb, "before_hi90": mb + 1.645 * sb,
                               "after": ma, "after_lo90": ma - 1.645 * sa, "after_hi90": ma + 1.645 * sa, "change": ma - mb}
                if key == "style":
                    w = plain_shift(m, ma - mb, settings["metrics"][m]["scale"][1])
                    if w:
                        rec["shifts"].append({"metric": m, "words": w, "size_sd": abs(ma - mb) / settings["metrics"][m]["scale"][1]})
        rec["shifts"] = sorted(rec["shifts"], key=lambda s: -s["size_sd"])
        for lab, d in (("before", bef), ("after", aft)):
            k = pd.MultiIndex.from_arrays([d.match_id, d.team_id])
            t = tot.reindex(k).sum()
            mm = pm.reindex(k).sum()
            rec[lab] = {"ppg": float(pts.reindex(k).mean()), "shots_p90": 90 * t.np_shots / t.minutes, "npxg_for_p90": 90 * t.npxg / t.minutes,
                        "shots_against_p90": 90 * t.np_shots_against / t.minutes, "npxg_against_p90": 90 * t.npxg_against / t.minutes,
                        "share_leading": mm.get("leading", 0) / t.minutes, "share_drawing": mm.get("drawing", 0) / t.minutes,
                        "share_trailing": mm.get("trailing", 0) / t.minutes}
        main = [s["words"] for s in rec["shifts"] if not s["metric"].startswith("axis")][:3] or [s["words"] for s in rec["shifts"]][:2]
        rec["summary"] = (f"Under {e.after_manager}, {e.team}: " + (", ".join(main) if main else "a similar style") +
                          f"; points per game {rec['before']['ppg']:.2f} → {rec['after']['ppg']:.2f}, npxG share "
                          f"{rec['before']['npxg_for_p90'] / (rec['before']['npxg_for_p90'] + rec['before']['npxg_against_p90']):.2f} → "
                          f"{rec['after']['npxg_for_p90'] / (rec['after']['npxg_for_p90'] + rec['after']['npxg_against_p90']):.2f}, time spent losing "
                          f"{100 * rec['before']['share_trailing']:.0f}% → {100 * rec['after']['share_trailing']:.0f}%.")
        out.append(rec)
    es = json.loads((ROOT / "app" / "data" / "results.json").read_text(encoding="utf-8"))["v2"]["event_study_vs_placebo"]
    n_out = sum(1 for v in es.values() if v["evidence"])
    jumps = pd.read_csv(CTX / "style_ratings_v1" / "manager_change_jumps.csv", encoding="utf-8") if (CTX / "style_ratings_v1" / "manager_change_jumps.csv").exists() else None
    headline = ("Style often changes after a manager change, but the results tested did not change reliably compared with placebo dates: "
                f"in the pre-registered event study of these 15 changes, {n_out} of {len(es)} estimates of the players' output fell outside the "
                "range produced by placebo dates, about what chance alone gives. Points and team xG below are descriptive, not a test.")
    return {"headline": headline, "event_study": {"n_estimates": len(es), "n_outside_placebo": n_out, "estimates": es},
            "style_jumps": jumps.to_dict("records") if jumps is not None else None, "window": W, "changes": out}


def players_panel() -> dict:
    p = pd.read_parquet(OUT / "player_game_state.parquet")
    return {f"{r['season']}|{r['player_id']}|{r['team_id']}": r for r in p.to_dict("records")}


def numbers(S: dict) -> dict:
    """Every number the /models cards and the report chapter quote (read through the report's provenance reader)."""
    b = json.loads((gs.OUT / "build_summary.json").read_text(encoding="utf-8"))
    lg = pd.read_csv(OUT / "by_state_league.csv").drop_duplicates("state").set_index("state")
    rg = pd.read_csv(OUT / "regression_league.csv")
    cv = json.loads((OUT / "score_adjust_cv_scored.json").read_text(encoding="utf-8"))
    pre = json.loads((ROOT / "config" / "game_state_prereg_v1.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config" / "game_state_v1.json").read_text(encoding="utf-8"))
    import hashlib
    reg = {}
    for r in rg[rg.term.str.startswith("state:")].itertuples():
        reg[f"{r.metric}|{r.term.split(':')[1]}"] = {"coef": r.coef, "lo90": r.lo90, "hi90": r.hi90, "pct": r.pct_of_drawing,
                                                     "pct_lo90": r.pct_lo90, "pct_hi90": r.pct_hi90}
    league = {s: {m: float(lg.loc[s, m]) for m in ["minutes", "share_of_minutes", "shots_p90", "npxg_for_p90", "npxg_per_shot", "npxg_against_p90",
                                                  "npxg_share", "possession_share", "block_height_m", "directness", "ppda", "xg_incl_pen_for_p90"]}
              for s in ["leading", "drawing", "trailing", "leading_2plus", "leading_1", "trailing_1", "trailing_2plus"]}
    return {"matches": b["matches"], "score_matches": b["score_matches"], "own_goals": b["own_goals"], "dismissals_counted": b["dismissals_counted"],
            "dismissals_not_counted": b["dismissals_not_counted"], "share": b["share_all"], "league": league, "regression": reg,
            "cv": {"verdict": cv["verdict"], "folds_better": cv["folds_adjusted_better_primary"], "primary": cv["primary"], "secondary": cv["secondary"]},
            "prereg_settings_sha256": pre["settings_sha256"], "prereg_file_sha256": hashlib.sha256((ROOT / "config" / "game_state_prereg_v1.json").read_bytes()).hexdigest(),
            "config_settings_sha256": cfg["settings_sha256"], "config_file_sha256": hashlib.sha256((ROOT / "config" / "game_state_v1.json").read_bytes()).hexdigest(),
            "clusters": [c["name"] for c in S["clusters"]], "axis_names": {a: v["name"] for a, v in S["axis_names"].items()},
            "held_out": "registered, not run (2026-27 rounds 11+, at least 50 matches)"}


# --------------------------------------------------------------------------------------------- rankings for the report (display choices, not registered)
RANK = {"trailing_min_minutes": 270, "gm_min_minutes_leading_by_1": 450, "top": 5, "player_top": 10}


def rankings() -> dict:
    """Post-hoc display rankings: npxG change when trailing (team fixed-effect contrasts), game management, player movers (standardised shift)."""
    rt = pd.read_parquet(OUT / "regression_team.parquet")
    t = rt[(rt.metric == "npxg_for_p90") & (rt.contrast == "trailing_minus_drawing") & (rt.minutes_state >= RANK["trailing_min_minutes"])
           & (rt.minutes_drawing >= RANK["trailing_min_minutes"])].sort_values("diff", ascending=False)
    cols = ["season", "team", "diff", "lo90", "hi90", "pct_of_drawing", "minutes_state"]
    gm = pd.read_csv(OUT / "game_management.csv")
    g = gm[gm.minutes_leading_by_1 >= RANK["gm_min_minutes_leading_by_1"]].sort_values("vs_expected_p90")
    gcols = ["season", "team", "minutes_leading_by_1", "npxg_conceded_p90_leading_by_1", "expected_p90", "vs_expected_p90"]
    pl = pd.read_parquet(OUT / "player_game_state.parquet")
    mets = rules()["player_view_f"]["metrics"]
    z = pd.DataFrame({m: pl[f"{m}_shift"] / pl[f"{m}_raw"].std() for m in mets})
    pl["top_metric"] = z.abs().idxmax(axis=1)
    pl["z"] = z.abs().max(axis=1)
    def _m(top):
        return [{"season": r.season, "player_id": int(r.player_id), "player": r.player_name, "team": r.team, "minutes": r.minutes, "metric": r.top_metric,
               "raw": r[f"{r.top_metric}_raw"], "adj": r[f"{r.top_metric}_adj"], "shift": r[f"{r.top_metric}_shift"],
               "shift_lo90": r[f"{r.top_metric}_shift_lo90"], "shift_hi90": r[f"{r.top_metric}_shift_hi90"], "shift_sd": r.z} for _, r in top.iterrows()]
    lo = np.array([pl.at[i, f"{m}_shift_lo90"] for i, m in zip(pl.index, pl.top_metric)])
    hi = np.array([pl.at[i, f"{m}_shift_hi90"] for i, m in zip(pl.index, pl.top_metric)])
    ranked = pl.sort_values("z", ascending=False)
    clear = pl[(lo > 0) | (hi < 0)].sort_values("z", ascending=False)
    movers, movers_clear = _m(ranked.head(RANK["player_top"])), _m(clear.head(RANK["player_top"]))
    full = t[t.season.isin(["2024-25", "2025-26"])]
    return {"npxg_up_when_trailing_full_seasons": full.head(RANK["top"])[cols].to_dict("records"), "player_movers_range_excludes_zero": movers_clear,
            "rules": RANK, "n_trailing_eligible": len(t), "n_gm_eligible": len(g),
            "npxg_up_when_trailing": t.head(RANK["top"])[cols].to_dict("records"),
            "npxg_down_when_trailing": t.tail(RANK["top"]).iloc[::-1][cols].to_dict("records"),
            "game_management_best": g.head(RANK["top"])[gcols].to_dict("records"),
            "game_management_worst": g.tail(RANK["top"]).iloc[::-1][gcols].to_dict("records"),
            "player_movers": movers, "player_mover_rule": "largest |shift| / SD of the raw values across the 900-minute units, over the seven metrics"}


def main() -> int:
    R = rules()
    names = gt.team_names()
    S = styles(R, names)
    dump("styles.json", S)
    dump("team_pages.json", team_pages(names, S))
    dump("manager_changes.json", manager_changes(R, names))
    dump("players_panel.json", players_panel())
    (OUT / "v4_rankings.json").write_text(json.dumps(clean(rankings()), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "v4_numbers.json").write_text(json.dumps(clean(numbers(S)), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print({"axis_names": {a: v["name"] for a, v in S["axis_names"].items()}, "clusters": [(c["name"], c["description"]) for c in S["clusters"]]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
