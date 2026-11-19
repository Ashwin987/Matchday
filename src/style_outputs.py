"""style-ratings-v1 outputs (run by `python src/style_ratings.py final` AFTER the one-time test scoring; never
touches the test metrics, which live in the guard marker).

Writes data/context/style_ratings_prematch.parquet, style_ratings_fullseason.parquet (reporting_only), the
opponent-variance shares, manager-change jumps, the Chelsea check and docs/model_card_style_ratings.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import style_axes as sx  # noqa: E402
import style_ratings as sr  # noqa: E402

OUT, RDIR = cl.OUT, sr.RDIR
DEV = cl.DEV
LOW_CONF_N = 5


def ratings(t: pd.DataFrame, settings: dict, version: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pre, full, comp = [], [], {}
    order = t.groupby("team_id").cumcount()                         # t is in kickoff order
    low = (order < LOW_CONF_N).values
    for m in sr.metric_names(t):
        cfg = settings["metrics"][m]
        S = sr.Setup(t, m, scale=tuple(cfg["scale"]))
        r = sr.run(S, sr.unpack(cfg["theta"]["full"], not S.zero_sum, True), store=True, smooth=True)
        xs, vs = sr.rts(S, r["hist"])
        step = {h["match_id"]: k for k, h in enumerate(r["hist"])}
        k = np.array([step[mid] for mid in t.match_id])
        ia = sr.N_STATIC + S.team
        ib = sr.N_STATIC + S.N + S.team
        ob = sr.N_STATIC + S.N + S.opp
        sd = S.sd
        zs = S.zero_sum
        base = t[["season", "match_id", "date", "team_id", "team", "opponent_id", "opponent", "home"]].copy()
        base["metric"] = m
        p = base.copy()
        p["a_mean"], p["a_sd"] = r["a_mean"] * sd, np.sqrt(r["a_var"]) * sd
        p["b_mean"] = np.nan if zs else r["b_mean"] * sd
        p["b_sd"] = np.nan if zs else np.sqrt(r["b_var"]) * sd
        p["opp_b_mean"] = np.nan if zs else r["opp_b_mean"] * sd
        p["pred_mean"] = r["pred_mean"] * sd + S.center
        p["pred_sd"] = np.sqrt(r["pred_var"]) * sd
        p["observed"] = S.y * sd + S.center
        p["low_confidence"] = low
        p["zero_sum"] = zs
        pre.append(p)
        f = base.copy()
        f["a_mean"], f["a_sd"] = xs[k, ia] * sd, np.sqrt(vs[k, ia]) * sd
        f["b_mean"] = np.nan if zs else xs[k, ib] * sd
        f["b_sd"] = np.nan if zs else np.sqrt(vs[k, ib]) * sd
        f["opp_b_mean"] = np.nan if zs else xs[k, ob] * sd
        f["reporting_only"] = True
        full.append(f)
        comp[m] = {"a": xs[k, ia], "opp_b": None if zs else xs[k, ob], "opp_a": xs[k, sr.N_STATIC + S.opp], "y": S.y,
                   "zero_sum": zs, "sd": sd}
    pre = pd.concat(pre, ignore_index=True)
    full = pd.concat(full, ignore_index=True)
    for d in (pre, full):
        d.insert(0, "version", sr.VERSION)
        d.insert(1, "data_version", version)
    return pre, full, comp


def variance_shares(t: pd.DataFrame, comp: dict) -> pd.DataFrame:
    """Share of match-to-match variance explained by the opponent effect (b) vs the team's own style (a), from the
    smoothed states at development observations (reporting only)."""
    dev = t.season.isin(DEV).values
    rows = []
    for m, c in comp.items():
        ok = dev & ~np.isnan(c["y"])
        va = np.var(c["a"][ok])
        vy = np.var(c["y"][ok])
        if c["zero_sum"]:
            vb = np.var(c["opp_a"][ok])
            rows.append({"metric": m, "var_own_a_share_of_y": va / vy, "var_opponent_share_of_y": vb / vy,
                         "opponent_share_of_a_plus_b": vb / (va + vb), "note": "zero-sum: opponent enters as -a_j"})
        else:
            vb = np.var(c["opp_b"][ok])
            rows.append({"metric": m, "var_own_a_share_of_y": va / vy, "var_opponent_share_of_y": vb / vy,
                         "opponent_share_of_a_plus_b": vb / (va + vb), "note": ""})
    return pd.DataFrame(rows)


def manager_changes(t: pd.DataFrame) -> pd.DataFrame:
    mbm = pd.read_parquet(OUT / "manager_by_match.parquet", columns=["match_id", "team_id", "manager"])
    x = t[["season", "match_id", "team_id", "team", "kickoff"]].merge(mbm, on=["match_id", "team_id"], how="left")
    x = x.sort_values(["team_id", "kickoff"])
    x["k"] = x.groupby(["team_id", "season"]).cumcount()
    x["change"] = (x.groupby(["team_id", "season"]).manager.shift() != x.manager) & (x.k > 0)
    return x


def manager_jumps(pre: pd.DataFrame, t: pd.DataFrame, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """|pre-match a after 5 matches - pre-match a at the first match under a new manager| vs every 5-match window
    without a change (same team-season). Development seasons; descriptive only."""
    x = manager_changes(t)
    x = x[x.season.isin(DEV)]
    rng = np.random.default_rng(seed)
    rows, listing = [], []
    for m, d in pre[pre.season.isin(DEV)].groupby("metric"):
        a = d.set_index(["match_id", "team_id"]).a_mean
        ch, rnd = [], []
        for (tm, s), g in x.groupby(["team_id", "season"]):
            g = g.reset_index(drop=True)
            vals = a.reindex(list(zip(g.match_id, g.team_id))).values
            chg = set(g.index[g.change])
            for j in range(len(g) - 5):
                jump = abs(vals[j + 5] - vals[j])
                if j in chg:
                    ch.append(jump)
                    if m == "axis1":
                        listing.append({"team": g.team[j], "season": s, "first_match_new_manager": g.match_id[j],
                                        "manager": g.manager[j]})
                elif not chg & set(range(j + 1, j + 6)):
                    rnd.append(jump)
        ch, rnd = np.array(ch), np.array(rnd)
        perm = np.array([rng.choice(rnd, len(ch), replace=False).mean() for _ in range(2000)]) if len(ch) else np.array([np.nan])
        rows.append({"metric": m, "changes": len(ch), "random_windows": len(rnd), "mean_jump_change": ch.mean(),
                     "mean_jump_random": rnd.mean(), "ratio": ch.mean() / rnd.mean(),
                     "share_random_means_below": float((perm < ch.mean()).mean())})
    return pd.DataFrame(rows), pd.DataFrame(listing)


def chelsea_check(t: pd.DataFrame, pre: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    x = manager_changes(t)
    ch = x[(x.team == "Chelsea") & (x.season == "2025-26")].copy()
    ch["spell"] = ch.change.cumsum()
    ch["spell_label"] = ch.spell.astype(str) + ": " + ch.manager
    rows = []
    for m in ("block_height_mix_m", "recv_mean_x_m", "recv_share_behind_block"):
        f = full[(full.metric == m)].set_index(["match_id", "team_id"])
        p = pre[(pre.metric == m)].set_index(["match_id", "team_id"])
        for lab, g in ch.groupby("spell_label", sort=False):
            key = list(zip(g.match_id, g.team_id))
            rows.append({"metric": m, "spell": lab, "matches": len(g), "raw_mean": p.loc[key]["observed"].mean(),
                         "adjusted_a_fullseason": f.loc[key].a_mean.mean(), "adjusted_a_prematch_end":
                         p.loc[key[-1]].a_mean, "opponent_effect_faced": f.loc[key].opp_b_mean.mean()})
        s = full[(full.metric == m) & (full.season == "2025-26")]
        raw = pre[(pre.metric == m) & (pre.season == "2025-26")].groupby("team")["observed"].mean()
        adj = s.groupby("team").a_mean.mean()
        rows.append({"metric": m, "spell": "season rank among 20 (1 = highest)", "matches": 38,
                     "raw_mean": float(raw.rank(ascending=False)["Chelsea"]),
                     "adjusted_a_fullseason": float(adj.rank(ascending=False)["Chelsea"]),
                     "adjusted_a_prematch_end": np.nan, "opponent_effect_faced": np.nan})
    return pd.DataFrame(rows)


def build_all() -> dict:
    version = cl.data_version()
    settings, h = sr.settings_and_hash()
    t = sr.load_frame()
    pre, full, comp = ratings(t, settings, version)
    keep = ["version", "data_version", "season", "team", "team_id", "match_id", "date", "opponent", "home", "metric",
            "a_mean", "a_sd", "b_mean", "b_sd", "opp_b_mean", "pred_mean", "pred_sd", "observed", "low_confidence",
            "zero_sum"]
    pre[keep].to_parquet(OUT / "style_ratings_prematch.parquet", index=False)
    full.to_parquet(OUT / "style_ratings_fullseason.parquet", index=False)
    vs = variance_shares(t, comp)
    vs.to_csv(RDIR / "opponent_variance_share.csv", index=False)
    mj, ml = manager_jumps(pre, t)
    mj.to_csv(RDIR / "manager_change_jumps.csv", index=False)
    ml.to_csv(RDIR / "manager_changes_dev.csv", index=False)
    cc = chelsea_check(t, pre, full)
    cc.to_csv(RDIR / "chelsea_2025_26_check.csv", index=False)
    write_card(settings, h, vs, mj, cc)
    return {"pre": pre, "full": full, "variance": vs, "jumps": mj, "chelsea": cc}


def md(df: pd.DataFrame, nd: int = 3) -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(nd)
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in d.values)


def write_card(settings: dict, h: str, vs: pd.DataFrame, mj: pd.DataFrame, cc: pd.DataFrame) -> None:
    meta = json.loads((OUT / "style_axes_meta.json").read_text(encoding="utf-8"))
    load = pd.read_parquet(OUT / "style_axes_loadings.parquet")
    arch = pd.read_parquet(OUT / "archetypes.parquet")
    dev = pd.read_csv(RDIR / "validation_dev.csv")
    marker = json.loads(sr.MARKER.read_text(encoding="utf-8"))
    test = pd.DataFrame(marker["results"])
    hp = pd.DataFrame([{"metric": m, **{k: round(v, 4) for k, v in sr.unpack(c["theta"]["full"], not c["zero_sum"]).items()
                                         if k not in ("opponent", "game_state")}, "scale_sd": round(c["scale"][1], 4)}
                       for m, c in settings["metrics"].items()])

    def piv(d, col):
        return d.pivot(index="metric", columns="model", values=col)[sr.MODELS].reset_index()

    names = meta["axis_names"]
    arch_lines = []
    for a, g in arch.groupby("archetype"):
        means = meta["archetype_means"][str(a)] if str(a) in meta["archetype_means"] else meta["archetype_means"][a]
        arch_lines.append(f"- **Archetype {a}** (development centre: " + ", ".join(f"{k} {v:+.2f}" for k, v in means.items())
                          + "): " + ", ".join(f"{r.team} {r.season}" for r in g.sort_values(["season", "team"]).itertuples()))
    L = load.set_index("descriptor")[[c for c in load.columns if c.startswith("axis")]]
    lines = [
        "# Model card: style ratings v1 (style-ratings-v1)", "",
        f"- **Version:** {sr.VERSION} · **Data version:** {settings['data_version']}",
        "- **Code:** src/style_axes.py (axes, archetypes), src/style_ratings.py (state-space model, selection, test),",
        "  src/style_outputs.py (outputs, this card), src/context_lpo.py (leave-player-out descriptors)",
        "- **Inputs:** team_match_style_v1_2 (v1 descriptors, v1.1 block and reception measures, v1.2 offside trap",
        "  usage), possession_phases_v1_5 (phase shares), manager_by_match (validated, no double-covered matches).",
        "- **Development:** 2024-25 and 2025-26. **Test:** 2026-27 rounds 1-10, never used by any context model,",
        "  scored once (marker data/context/style_ratings_v1/test_scored.json, metrics stored with it).", "",
        "## Style axes (development seasons)", "",
        f"Descriptors with split-half reliability >= 0.6 in both development seasons ({len(meta['descriptors_used'])}): "
        + ", ".join(meta["descriptors_used"]) + ". offside_line_m is deprecated and never used.",
        "Transforms: log PPDA, logit for shares, square root for counts; standardised on development data.",
        f"Maximum-likelihood factor analysis, varimax rotation; parallel analysis kept {meta['k_parallel']} factors "
        f"(used {meta['k']}). Variance explained: " + ", ".join(f"axis{i + 1} {v:.1%}" for i, v in enumerate(meta["variance_explained"])) + ".", "",
        md(L.reset_index(), 2), "",
        *[f"- **axis{i + 1}: {names[f'axis{i + 1}'][0]}**: {names[f'axis{i + 1}'][1]}." for i in range(meta["k"])], "",
        "## Archetypes", "",
        "Gaussian mixture on standardised development team-season axis scores, diagonal covariance with a 0.1 floor, "
        f"3-6 components by BIC with every component holding >= 3 team-seasons -> {meta['n_archetypes']} archetypes. "
        "Without the floor, BIC preferred components holding one team-season (Nottingham Forest 2024-25); the floor "
        "and the minimum size were set after seeing that. 2026-27 team-seasons (10 matches) are assigned with the "
        "fitted model, not refitted.", "", *arch_lines, "",
        "## Model", "",
        "For team i against j in match m (metric standardised with its development mean and SD):", "",
        "    y = mu + h*home + a_i(t) + b_j(t) + g'z + e,   e ~ N(0, r)", "",
        "z = shares of the match's minutes leading, trailing, with a man more and with a man fewer (team i's side).",
        "a_i (own style) and b_j (the effect j induces on its opponents) follow random walks between matches",
        "(variance q_a, q_b per match). At a new season a and b shrink toward 0 by (1 - s) with the marginal prior kept",
        "at v0; a promoted team (not in the previous season) restarts at a ~ N(m_p, v_p). mu, h, g are static states",
        "with a diffuse prior. **Zero-sum metrics** (possession share, field tilt): one observation per match, the",
        "home value minus 0.5 = h + a_home - a_away + g'z + e (no mu, no b). **Counts** (offside_trap_usage): square",
        "root. The filter runs forward in kickoff order; both teams' observations of a match are predicted jointly",
        "before either updates the state, so a pre-match rating uses earlier matches only. An RTS smoother gives",
        "full-season ratings (reporting_only = true, never model input). Ratings in each team's first 5 matches are",
        "flagged low_confidence.", "",
        "## Hyperparameters (chosen on 2024-25 + 2025-26 only, frozen)", "",
        f"Maximum one-step-ahead predictive log-likelihood (Nelder-Mead) on development matches only. settings sha256 `{h}`. "
        "Values in standardised units (scale_sd = the metric's development SD). The promoted-team prior is learned "
        "from the three teams promoted into 2025-26 only, so it is weakly identified.", "",
        md(hp, 4), "",
        "## Development validation (one-step-ahead, out of sample by construction)", "",
        "RMSE (metric units):", "", md(piv(dev, "rmse"), 3), "",
        "Predictive log-likelihood per observation (standardised units; higher is better):", "", md(piv(dev, "ll_per_obs"), 3), "",
        "Coverage of the 80% / 90% predictive intervals:", "",
        md(dev.assign(cov=dev.cover80.round(3).astype(str) + " / " + dev.cover90.round(3).astype(str))
           .pivot(index="metric", columns="model", values="cov")[sr.MODELS].reset_index(), 3), "",
        "## How much opponents matter (smoothed states, development observations)", "", md(vs, 3), "",
        "## Manager changes (development; descriptive only, no claim about results)", "",
        "Mean |change in pre-match a| over the 5 matches after a change vs all 5-match windows without one "
        "(share_random_means_below = share of 2,000 random draws of the same size with a smaller mean).", "",
        md(mj, 3), "",
        "## Sense check: Chelsea 2025-26", "", md(cc, 3), "",
        f"## Test: 2026-27 rounds 1-10 (scored once on {marker['scored_at']})", "",
        "RMSE:", "", md(piv(test, "rmse"), 3), "", "Log-likelihood per observation:", "", md(piv(test, "ll_per_obs"), 3), "",
        "Coverage 80% / 90%:", "",
        md(test.assign(cov=test.cover80.round(3).astype(str) + " / " + test.cover90.round(3).astype(str))
           .pivot(index="metric", columns="model", values="cov")[sr.MODELS].reset_index(), 3), "",
        "## Known limits", "",
        "- Event data only: no tracking, so lines, pressing and space are inferred from on-ball events.",
        "- Several descriptors have low reliability and were left out of the axes (e.g. PPDA 0.54 in 2024-25, "
        "counter-press measures, interception and tackle heights).",
        "- Formation labels are dominated by 4-2-3-1 (959 of 1,720 starting formations), so shape carries little signal.",
        "- The offside line was rejected as a measure (it records where offside passes were aimed); "
        "provoked_line_height failed the reliability rule; only offside_trap_usage (a count) is used.",
        "- The promoted-team prior rests on three teams; 2024-25 starts every team from the same prior.",
        "- Hyperparameters are per metric; opponent effects are additive and constant within a match.",
    ]
    (cl.ROOT / "docs" / "model_card_style_ratings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
