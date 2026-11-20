"""xPass v2 outputs (run by `python src/xpass_v2_model.py final` after the one-time test scoring).

Writes, all new files (xpass-v1 untouched): data/model/xpass_v2/xpass_v2_predictions.parquet, player / keeper / team
PCOE tables (as v1: 200 bootstrap refits by match x 5 outcome draws), analyses (PCOE by team style and position,
v1 vs v2; high-press vs low-block surfaces; biggest PCOE changes), the v2 section of docs/model_card_xpass.md and
config/xpass_v2_preregistration.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_model as v1  # noqa: E402
import xpass_features as xpf  # noqa: E402
import xpass_model as xm  # noqa: E402
import xpass_v2_features as f2  # noqa: E402
import xpass_v2_model as m2  # noqa: E402
from build_player_tables import data_version  # noqa: E402

OUT = m2.OUT
DEV = xm.DEV
PREREG = xm.ROOT / "config" / "xpass_v2_preregistration.json"
CARD_MARK = "\n\n# xPass v2 (xpass-v2): xPass v1 plus pre-match team context\n"


def chosen_key(settings) -> str:
    return "START-ONLY (v2 grid)" if not settings["groups_kept"] else "+".join(["START-ONLY"] + settings["groups_kept"])


def v1like(settings) -> dict:
    return {"main_model": "GBM", "main_features": settings["features"], "main_gbm_params": settings["gbm_params"]}


def style_tertiles(d: pd.DataFrame) -> pd.DataFrame:
    """v1's team-style definition: per season, tertile of the team's mean passes-so-far in the possession."""
    poss = d.groupby(["season", "team"]).poss_passes.mean().rename("mean_poss_passes").reset_index()
    poss["style"] = poss.groupby("season").mean_poss_passes.transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["direct", "middle", "possession"]))
    return poss


def pcoe_by_style(d, players: dict, teams: dict) -> pd.DataFrame:
    st = style_tertiles(d)
    rows = []
    for ver in players:
        ts = teams[ver].merge(st, on=["season", "team"])
        e = players[ver][players[ver].passes_open_play >= 1000].merge(st, on=["season", "team"])
        for s in ("possession", "middle", "direct"):
            rows.append({"version": ver, "style": s, "team_pcoe_per100": ts[ts["style"] == s].pcoe_per100.mean(),
                         "team_difficulty": ts[ts["style"] == s].difficulty.mean(),
                         "player_pcoe_per100_open_play": e[e["style"] == s].pcoe_per100_open_play.mean(), "players": int((e["style"] == s).sum())})
    return pd.DataFrame(rows)


def pcoe_by_position(players: dict) -> pd.DataFrame:
    rows = []
    for ver, p in players.items():
        e = p[p.passes_open_play >= 1000]
        for g, x in e.groupby("position_group"):
            rows.append({"version": ver, "position_group": g, "players": len(x), "median_pcoe_per100": x.pcoe_per100_open_play.median(),
                         "mean_pcoe_per100": x.pcoe_per100_open_play.mean()})
    return pd.DataFrame(rows)


def surfaces(model, d, settings) -> dict:
    """Completion surface for a short forward ground pass against a high press (top 20% of the opponent's pre-match
    pressing height) vs a low block (bottom 20%): the opponent profile is the mean OPP vector of each group."""
    from viz.build_xpass_visuals import surface_frame
    xs, ys = np.arange(1, 105, 1.0), np.arange(0.5, 68, 1.0)
    q80, q20 = d.opp_press_h_mean.quantile([0.8, 0.2])
    hi, lo = d[d.opp_press_h_mean >= q80], d[d.opp_press_h_mean <= q20]
    op = d[d.start_open_play == 1]
    base = {"start_open_play": 1, "restart_type": "none", "regain_x": float(op.regain_x.median()),
            "secs_since_regain": float(op.secs_since_regain.median()),
            **{c: float(d[c].mean()) for c in f2.OWN["num"]}}
    out = {"q80": float(q80), "q20": float(q20)}
    X, Y = np.meshgrid(xs, ys)
    for name, grp in (("high_press", hi), ("low_block", lo)):
        cfg = {"angle_fn": lambda x, y: np.zeros_like(x), **base, **{c: float(grp[c].mean()) for c in f2.OPP["num"]}}
        f = surface_frame(d, xs, ys, dict(cfg), xpf)
        z = model.predict(f).reshape(len(ys), len(xs))
        out[name] = z
        out[f"{name}_profile"] = {c: float(grp[c].mean()) for c in f2.OPP["num"]}
    zones = {"own third (x < 35)": X < 35, "middle third": (X >= 35) & (X < 70), "final third (x >= 70)": X >= 70,
             "whole pitch": np.ones_like(X, bool)}
    out["table"] = pd.DataFrame([{"zone": k, "high_press": out["high_press"][m].mean(), "low_block": out["low_block"][m].mean(),
                                  "difference": out["high_press"][m].mean() - out["low_block"][m].mean()} for k, m in zones.items()])
    out["xs"], out["ys"] = xs, ys
    return out


def biggest_changes(d, p1, p2, players: dict, n: int = 10, settings: dict | None = None) -> pd.DataFrame:
    a = players["v1"][["season", "player_id", "team_id", "player_name", "team", "position_group", "passes", "pcoe_per100"]]
    b = players["v2"][["season", "player_id", "team_id", "pcoe_per100"]]
    j = a.merge(b, on=["season", "player_id", "team_id"], suffixes=("_v1", "_v2"))
    j = j[j.passes >= 1000].copy()
    j["change"] = j.pcoe_per100_v2 - j.pcoe_per100_v1
    top = j.reindex(j.change.abs().sort_values(ascending=False).index).head(n)
    t = d[["season", "player_id", "team_id", "calib_group"] + f2.OWN["num"] + f2.OPP["num"]].copy()
    t["dexp"] = p2 - p1
    rows = []
    for r in top.itertuples():
        x = t[(t.season == r.season) & (t.player_id == r.player_id) & (t.team_id == r.team_id)]
        by = x.groupby("calib_group").dexp.sum() / len(x) * 100
        main = by.abs().idxmax()
        rows.append({"season": r.season, "player": r.player_name, "team": r.team, "position": r.position_group,
                     "passes": int(r.passes), "pcoe_per100_v1": r.pcoe_per100_v1, "pcoe_per100_v2": r.pcoe_per100_v2,
                     "change": r.change, "expected_change_per100": float((x.dexp.sum()) / len(x) * 100),
                     "main_pass_type": main, "main_type_contribution": float(by[main]),
                     "team_ppp_rating": float(x.own_ppp_mean.mean()), "team_possession_axis": float(x.own_poss_direct_mean.mean()),
                     "opp_press_height_faced": float(x.opp_press_h_mean.mean()), "opp_block_height_faced": float(x.opp_block_h_mean.mean())})
    out = pd.DataFrame(rows)
    out["reason"] = [reason(r, settings) for r in out.itertuples()]
    return out


V1_PARAMS = {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 63, "min_samples_leaf": 50}   # xpass-v1 settings.json


def reason(r, settings: dict | None = None) -> str:
    """The reason names only inputs the chosen v2 model actually has: if no context group was kept, the change can
    only come from the retuned boosting settings, and team style / opponent pressing are not mentioned as causes."""
    more = "more" if r.expected_change_per100 > 0 else "fewer"
    feats = set(xm.spec_features(settings["features"])) if settings else set(f2.OPP["num"] + f2.OWN["num"])
    has_opp, has_own = bool(feats & set(f2.OPP["num"])), bool(feats & set(f2.OWN["num"]))
    if not (has_opp or has_own or feats & set(f2.START["num"] + f2.START["bin"] + f2.START["cat"])):
        p = settings["gbm_params"]
        tuned = ", ".join(f"{k.replace('_', ' ')} {V1_PARAMS[k]} -> {p[k]}" for k in p if p[k] != V1_PARAMS.get(k))
        return (f"retuning only (v2 has no team-context feature; {tuned or 'per-fold settings'}): v2 expects "
                f"{abs(r.expected_change_per100):.1f} {more} completions per 100 passes, mostly on {r.main_pass_type} "
                f"({r.main_type_contribution:+.1f})")
    ctx = []
    if has_own and abs(r.team_ppp_rating) > 0.4:
        ctx.append(f"{'possession-heavy' if r.team_ppp_rating > 0 else 'direct'} team (passes-per-possession rating {r.team_ppp_rating:+.2f})")
    if has_opp and abs(r.opp_press_height_faced) > 0.5:
        ctx.append(f"opponents pressed {'higher' if r.opp_press_height_faced > 0 else 'lower'} than average ({r.opp_press_height_faced:+.1f} m)")
    return (f"v2 expects {abs(r.expected_change_per100):.1f} {more} completions per 100 passes, mostly on {r.main_pass_type} "
            f"({r.main_type_contribution:+.1f}); " + ("; ".join(ctx) if ctx else "context close to average"))


PATH_B_KEY = "START-ONLY+START"


def point_pcoe(d, p, players_v1: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PCOE point estimates (no intervals) from out-of-fold predictions `p`, with v1's definitions: team-season PCOE
    per 100 over all passes by style tertile; median open-play PCOE per 100 by position (1,000+ open-play passes)."""
    t = pd.DataFrame({"season": d.season.values, "team": d.team.values, "player_id": d.player_id.values,
                      "team_id": d.team_id.values, "r": d.completed.values - p, "op": (d.set_piece == "none").values})
    ts = t.groupby(["season", "team"]).r.agg(["sum", "size"]).reset_index()
    ts["pcoe_per100"] = ts["sum"] / ts["size"] * 100
    ts = ts.merge(style_tertiles(d), on=["season", "team"])
    style = ts.groupby("style", observed=True).pcoe_per100.mean().reindex(["possession", "middle", "direct"])
    pl = t[t.op].groupby(["season", "player_id", "team_id"]).r.agg(["sum", "size"]).reset_index()
    pl = pl[pl["size"] >= 1000].merge(players_v1[["season", "player_id", "team_id", "position_group"]],
                                      on=["season", "player_id", "team_id"])
    pl["pcoe_per100_open_play"] = pl["sum"] / pl["size"] * 100
    pos = pl.groupby("position_group").pcoe_per100_open_play.median()
    return style.rename("team_pcoe_per100").reset_index(), pos.rename("median_pcoe_per100").reset_index()


def rebuild_card() -> None:
    """Rebuild the biggest-changes table and the model card from saved outputs (no bootstrap, no test scoring)."""
    settings, h = m2.settings_and_hash()
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    d, _ = xm.dev_frame(m2.load())
    d = xm.as_goal(d)
    oof = pd.read_parquet(OUT / "oof_dev.parquet")
    assert (oof.event_uid.values == d.event_uid.values).all()
    p1, p2 = oof.xpass_v1.values, oof[f"oof_{chosen_key(settings)}"].values
    pl = {"v1": pd.read_parquet(xm.OUT / "player_season_xpass.parquet"), "v2": pd.read_parquet(OUT / "player_season_xpass_v2.parquet")}
    big = biggest_changes(d, p1, p2, pl, settings=settings)
    big.to_csv(OUT / "biggest_pcoe_changes.csv", index=False)
    style = pd.read_csv(OUT / "pcoe_by_team_style_v1_v2.csv")
    pos = pd.read_csv(OUT / "pcoe_by_position_v1_v2.csv")
    s = np.load(OUT / "surfaces.npz")
    surf = {"table": pd.read_csv(OUT / "surface_high_press_vs_low_block.csv"), "high_press": s["high_press"], "low_block": s["low_block"]}
    q80, q20 = d.opp_press_h_mean.quantile([0.8, 0.2])
    surf["q80"], surf["q20"] = float(q80), float(q20)
    chk_s, chk_p = point_pcoe(d, p1, pl["v1"])        # v1 through the same function: must reproduce v1's published numbers
    b_s, b_p = point_pcoe(d, oof[f"oof_{PATH_B_KEY}"].values, pl["v1"])
    v2_s, v2_p = point_pcoe(d, p2, pl["v1"])
    pathb = {"style": chk_s.rename(columns={"team_pcoe_per100": "v1"}).merge(v2_s.rename(columns={"team_pcoe_per100": "v2 (chosen)"}))
             .merge(b_s.rename(columns={"team_pcoe_per100": "path (b) START, not chosen"})),
             "position": chk_p.rename(columns={"median_pcoe_per100": "v1"}).merge(v2_p.rename(columns={"median_pcoe_per100": "v2 (chosen)"}))
             .merge(b_p.rename(columns={"median_pcoe_per100": "path (b) START, not chosen"}))}
    pathb["style"].to_csv(OUT / "pcoe_by_team_style_incl_path_b.csv", index=False)
    pathb["position"].to_csv(OUT / "pcoe_by_position_incl_path_b.csv", index=False)
    write_card(settings, h, dev, style, pos, surf, big, pathb=pathb)


def build_all(r: dict) -> dict:
    t0 = time.time()
    version = data_version()
    settings, h = m2.settings_and_hash()
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    df = m2.load()
    d, fold_of = xm.dev_frame(df)
    d = xm.as_goal(d)
    oof = pd.read_parquet(OUT / "oof_dev.parquet")
    assert (oof.event_uid.values == d.event_uid.values).all()
    p2 = oof[f"oof_{chosen_key(settings)}"].values
    p1 = oof.xpass_v1.values
    # per-pass predictions (development out-of-fold; 2026-27 from the final model)
    rest = df[~df.season.isin(DEV)].reset_index(drop=True)
    model = r["model"]
    pred = pd.concat([pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "xpass_v2": p2, "xpass_v1": p1,
                                    "eval_status": "out-of-fold"}),
                      pd.DataFrame({"event_uid": rest.event_uid, "season": rest.season, "xpass_v2": model.predict(rest),
                                    "xpass_v1": np.nan,
                                    "eval_status": np.where(rest.match_id.isin(xm.test_match_ids()), "test (scored once)",
                                                            "not evaluated")})], ignore_index=True)
    pv1 = pd.read_parquet(xm.OUT / "xpass_predictions.parquet", columns=["event_uid", "xpass"]).set_index("event_uid").xpass
    pred["xpass_v1"] = pred.event_uid.map(pv1)
    pred["model_version"], pred["data_version"] = m2.MODEL_VERSION, version
    pred.to_parquet(OUT / "xpass_v2_predictions.parquet", index=False)
    # PCOE tables with v1's method
    boot = xm.bootstrap_groups(d, p2, v1like(settings))
    print(f"  bootstrap done ({time.time() - t0:.0f}s)", flush=True)
    players, keepers, team_match, team_season = xm.tables(d, p2, boot, version)
    for x in (players, keepers, team_match, team_season):
        x["model_version"] = m2.MODEL_VERSION
    players.to_parquet(OUT / "player_season_xpass_v2.parquet", index=False)
    keepers.to_parquet(OUT / "keeper_distribution_xpass_v2.parquet", index=False)
    team_match.to_parquet(OUT / "team_match_xpass_v2.parquet", index=False)
    team_season.to_parquet(OUT / "team_season_xpass_v2.parquet", index=False)
    pl = {"v1": pd.read_parquet(xm.OUT / "player_season_xpass.parquet"), "v2": players}
    tm = {"v1": pd.read_parquet(xm.OUT / "team_season_xpass.parquet"), "v2": team_season}
    style = pcoe_by_style(d, pl, tm)
    pos = pcoe_by_position(pl)
    surf = surfaces(model, d, settings)
    big = biggest_changes(d, p1, p2, pl, settings=settings)
    style.to_csv(OUT / "pcoe_by_team_style_v1_v2.csv", index=False)
    pos.to_csv(OUT / "pcoe_by_position_v1_v2.csv", index=False)
    surf["table"].to_csv(OUT / "surface_high_press_vs_low_block.csv", index=False)
    np.savez_compressed(OUT / "surfaces.npz", xs=surf["xs"], ys=surf["ys"], high_press=surf["high_press"], low_block=surf["low_block"])
    big.to_csv(OUT / "biggest_pcoe_changes.csv", index=False)
    prereg = {"model": m2.MODEL_VERSION, "compared_with": "xpass-v1", "settings_sha256": h, "data_version": version,
              "registered_on": time.strftime("%Y-%m-%d"),
              "test_set": "2026-27 matches from round 11 onwards, run once when at least 100 such matches are saved",
              "rule": "v2 replaces v1 only if its log loss beats v1's in >= 4 of 5 match-grouped folds of the new matches, "
                      "its pooled ECE is no worse than v1's (clarified: at most 0.002 above), and by pass type (>= 1,000 passes) its ECE is no more than "
                      f"{m2.TYPE_TOL} above v1's with no group off by more than 0.03",
              "both models frozen": {"xpass-v1": "data/model/xpass_v1/settings.json", "xpass-v2": "data/model/xpass_v2/settings.json"}}
    PREREG.write_text(json.dumps(prereg, indent=1), encoding="utf-8")
    write_card(settings, h, dev, style, pos, surf, big)
    print(f"  outputs done ({time.time() - t0:.0f}s)", flush=True)
    return {"style": style, "position": pos, "surfaces": surf, "big": big}


def write_card(settings, h, dev, style, pos, surf, big, pathb: dict | None = None) -> None:
    md = v1._md
    marker = json.loads(m2.MARKER.read_text(encoding="utf-8"))
    v1m = json.loads(xm.MARKER.read_text(encoding="utf-8"))
    pa, pb = dev["paths"]["a"], dev["paths"]["b"]
    sel_a, sel_b = pd.DataFrame(pa["selection"]), pd.DataFrame(pb["selection"])
    st_row = sel_a[sel_a.group == "START"].iloc[0]

    def path_cmp(p, label):
        return {"path": label, "groups kept": ", ".join(p["groups_kept"]) or "none",
                "folds better than v1": p["folds_v2_better"], "pooled LL": p["v2_pooled"]["log_loss"],
                "pooled ECE": p["v2_pooled"]["ece"], "v1 pooled ECE": p["v1_pooled"]["ece"], "by-type rule": p["type_rule_ok"],
                "replaces v1": p["replaces_v1"]}
    kept_a = [r["group"] for r in pa["selection"] if r["kept"]]
    paths = pd.DataFrame([path_cmp({**pa, "groups_kept": kept_a}, "(a) strict"), path_cmp(pb, "(b) clarified")])
    folds =pd.DataFrame({"fold": range(1, 6), "v1 log loss": dev["v1_folds"]["log_loss"],
                          "v2 log loss": dev["runs"][chosen_key(settings)]["folds"]["log_loss"]})
    folds["v2 - v1"] = folds["v2 log loss"] - folds["v1 log loss"]
    pooled = pd.DataFrame([{"model": "xpass-v1", **dev["v1_pooled"]}, {"model": "xpass-v2", **dev["v2_pooled"]}])
    tcal = pd.DataFrame(dev["type_calibration"])
    test = pd.DataFrame([{"model": "xpass-v1 (recorded)", **v1m["results"]["main"]},
                         {"model": "xpass-v2", **marker["results"]["xpass-v2"]}])
    decision = ("v2 REPLACES v1 as current" if settings["replaces_v1"] else "v1 STAYS current (v2 does not meet the rule)")
    lines = [CARD_MARK.strip(), "",
             f"- **Model version:** xpass-v2 · **Data version:** {settings['data_version']} · **Context:** "
             f"{settings['style_ratings']} (settings {settings['style_ratings_settings_sha256'][:8]}...)",
             f"- **Settings sha256:** `{h}` · **Code:** src/xpass_v2_features.py, src/xpass_v2_model.py, src/xpass_v2_outputs.py",
             "- xpass-v1 is unchanged (file hashes tested); v2 writes only new files under data/model/xpass_v2/.", "",
             "## Context features (all known before the pass)", "",
             "- **START** (how the possession began, known at its start): open-play change vs restart, restart type, x where "
             "the possession began, seconds since an open-play regain (missing for restarts).",
             "- **OPP** (defending team's pre-match ratings, mean and sd): log PPDA, pressing height, mix-adjusted block height, "
             "defensive height axis, space conceded deep axis, reception depth.",
             "- **OWN** (passing team's pre-match ratings, mean and sd): possession vs direct axis, passes per possession, "
             "verticality axis.",
             "- Never used: phase labels (they look 10 s ahead), smoothed full-season ratings, any post-pass field or identity. "
             "Low-confidence ratings (first 5 matches) are kept with their larger sd.", "",
             "## Selection (development, out-of-fold, same 5 folds and seeds as v1)", "",
             "Groups added in the order START, OPP, OWN; kept only if log loss improves in all 5 folds and pooled ECE is no "
             "worse. Change in log loss per fold vs the current set.", "",
             "**Clarification of the ECE rule (made after results were seen).** Under the rule as first written (pooled ECE "
             f"may not rise at all), +START improved log loss in all 5 folds but its pooled ECE was {st_row.pooled_ece:.6f} "
             f"against the base's {st_row.pooled_ece_current:.6f} (both 0.0010 to four decimals), so it was rejected. The "
             "project owner then clarified \"no worse\" as \"pooled ECE may rise by at most 0.002\", the tolerance used for "
             "xG v1.1 and for the by-type check. Because this was decided after seeing the tie, both paths are reported; the "
             "final model is taken from path (b) only if it also beats v1 by the replacement rule.", "",
             "**Path (a), strict (as first run):**", "", md(sel_a, 5), "",
             "**Path (b), clarified (START kept; OPP and OWN re-tested on top of base+START; base and +START runs reused "
             "from (a)):**", "", md(sel_b, 5), "",
             "**Both paths against v1:**", "", md(paths, 5), "",
             f"Path (b) against v1 with no ECE tolerance would {'also pass' if pb.get('replaces_v1_without_tolerance') else 'NOT pass'} "
             f"(v2 pooled ECE {pb['v2_pooled']['ece']:.6f} vs v1 {pb['v1_pooled']['ece']:.6f}).", "",
             f"**Chosen path:** ({dev['chosen_path']}). **Groups kept:** {', '.join(settings['groups_kept']) or 'none'}. "
             f"**Tuned settings (all development data):** {settings['gbm_params']}. Per fold: {settings['fold_params']}.", "",
             "## v1 vs v2 on development data", "", md(folds, 5), "", md(pooled, 4), "", "By pass type (ECE):", "", md(tcal, 4), "",
             f"**Decision:** {decision}. v2 better in {dev['folds_v2_better']}/5 folds; pooled ECE "
             f"{dev['v2_pooled']['ece']:.6f} vs {dev['v1_pooled']['ece']:.6f} (tolerance {settings.get('ece_tolerance', 0.0)}); "
             f"pass-type rule {'met' if dev['type_rule_ok'] else 'not met'}.", "",
             "## PCOE by team style (team-level per 100 passes; style = v1's tertiles of passes-so-far)", "", md(style, 3), "",
             "## PCOE by position (open play, players with 1,000+ open-play passes)", "",
             md(pos.pivot(index="position_group", columns="version", values="median_pcoe_per100").reset_index(), 2), "",
             f"## Short forward ground pass: high press (top 20%, pressing height >= {surf['q80']:+.2f} m) vs low block "
             f"(bottom 20%, <= {surf['q20']:+.2f} m)", "", md(surf["table"], 4), "",
             *(["**The two surfaces are identical by construction:** no OPP feature passed selection in either path, so "
                "the chosen v2 model has no input that describes the opponent's press or block; the difference of 0 is "
                "not evidence that pressing does not matter.", ""]
               if not set(xm.spec_features(settings["features"])) & set(f2.OPP["num"]) else []),
             *(["## Descriptive: PCOE with path (b)'s model (base + START; not chosen)", "",
                "Point estimates from out-of-fold predictions (no intervals), v1's definitions. The v1 column is v1's "
                "out-of-fold predictions through the same code and reproduces v1's published numbers.", "",
                "Team PCOE per 100 passes by team style:", "", md(pathb["style"], 3), "",
                "Median open-play PCOE per 100 passes by position:", "", md(pathb["position"], 2), ""] if pathb else []),
             "## The 10 biggest PCOE changes from v1 to v2 (player-seasons with 1,000+ passes)", "",
             md(big[["season", "player", "team", "position", "passes", "pcoe_per100_v1", "pcoe_per100_v2", "change", "reason"]], 2), "",
             f"## Test: 2026-27 rounds 1-10 (scored once on {marker['scored_at']})", "",
             "**Same test matches as v1; v2 chosen on development data only.** v1's numbers are those it recorded when it was "
             "scored; these matches are not a clean test of the v1-vs-v2 choice.", "", md(test, 4), "",
             "## Pre-registered comparison", "",
             "The clean v1 vs v2 comparison runs ONCE on 2026-27 matches from round 11 onwards, when at least 100 such matches "
             "are saved, with the same rule as above: v2 replaces v1 only if it beats v1 in >= 4 of 5 match-grouped folds, "
             f"with pooled ECE no more than 0.002 above v1's (the clarified \"no worse\") and, by pass type (>= 1,000 passes), ECE no more than {m2.TYPE_TOL} above v1's and no "
             "group off by more than 0.03. Recorded in config/xpass_v2_preregistration.json.", ""]
    card = xm.CARD.read_text(encoding="utf-8")
    if CARD_MARK.strip() in card:
        card = card[:card.index(CARD_MARK.strip())].rstrip("\n")
    xm.CARD.write_text(card.rstrip("\n") + "\n\n" + "\n".join(lines), encoding="utf-8", newline="\n")   # keep v1's LF bytes
