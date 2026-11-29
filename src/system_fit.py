"""System fit v1: leave-player-out style, the player-match frame, the feature screen (amendment 1), the risk
profile and the pre-registered system-fit model (config/system_fit_preregistration.json).

    python src/system_fit.py lpo        leave-player-out team descriptors for every outfield player-match (checkpointed)
    python src/system_fit.py axes       LPO axis scores (frozen factor model) and LPO pre-match style ratings (frozen filter)
    python src/system_fit.py frame      player-match frame: outcomes (1)-(6), covariates, screen candidates

Later stages live in system_fit_screen.py, system_fit_risk.py and system_fit_model.py. Allowed matches only
(development seasons + 2026-27 rounds 1-10); the mover test is never run here.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_lpo as lpo  # noqa: E402
import roles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "system_fit"
LPO_DIR = OUT / "lpo"
DEV = ["2024-25", "2025-26"]
TEST = "2026-27"
CHUNK = 4                       # matches per LPO work unit
AXES = [f"axis{i}" for i in range(1, 6)]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------------------ LPO
def lpo_players(ev: pd.DataFrame, lu: pd.DataFrame) -> pd.DataFrame:
    """(match_id, team_id, player_id) of every outfield player with at least one event in the match."""
    e = ev[ev.player_id.notna()][["match_id", "team_id", "player_id"]].copy()
    e["player_id"] = e.player_id.astype("int64")
    # the player's lineup team (an event's team can be the opponent's for e.g. a card; use the lineup)
    l = lu[["match_id", "player_id", "team_id", "position"]].copy()
    l["player_id"] = l.player_id.astype("int64")
    e = e[["match_id", "player_id"]].drop_duplicates().merge(l, on=["match_id", "player_id"], how="inner")
    return e[e.position != "GK"][["match_id", "team_id", "player_id"]].sort_values(["match_id", "team_id", "player_id"])


def _lpo_chunk(args):
    idx, mids = args
    f = LPO_DIR / f"chunk_{idx:04d}.parquet"
    if f.exists():
        return idx, 0.0
    t0 = time.time()
    inp = cl.load_inputs(set(mids))
    lu = pd.read_parquet(cl.CLEAN / "lineups_all.parquet", columns=["match_id", "player_id", "team_id", "position"],
                         filters=[("match_id", "in", sorted(mids))])
    who = lpo_players(inp["events"], lu)
    w = lpo.mix_weights()
    evs, mts, fms, keys = [], [], [], []
    for mid in mids:
        ev = inp["events"][inp["events"].match_id == mid]
        mt = inp["matches"][inp["matches"].match_id == mid]
        fm = inp["formations"][inp["formations"].match_id == mid]
        variants = [(0, None)] + [(k + 1, int(p)) for k, p in enumerate(who[who.match_id == mid].player_id)]
        for k, pid in variants:
            sid = int(mid) * 100 + k
            e = ev if pid is None else lpo.without_player(ev, pid)
            evs.append(e.assign(match_id=sid))
            mts.append(mt.assign(match_id=sid))
            fms.append(fm.assign(match_id=sid))
            keys.append((sid, int(mid), -1 if pid is None else pid))
    t = lpo.descriptors_from_events(pd.concat(evs, ignore_index=True), pd.concat(mts, ignore_index=True),
                                    pd.concat(fms, ignore_index=True), inp["gk"], w)
    k = pd.DataFrame(keys, columns=["sid", "orig_match_id", "removed_player_id"])
    t = t.rename(columns={"match_id": "sid"}).merge(k, on="sid", how="left")
    # keep: the full rows (removed = -1, both teams) and, for each removed player, their own team's row
    pl_team = who.set_index(["match_id", "player_id"]).team_id
    own = [r.removed_player_id == -1 or pl_team.get((r.orig_match_id, r.removed_player_id)) == r.team_id
           for r in t[["orig_match_id", "removed_player_id", "team_id"]].itertuples()]
    t = t[own]
    cols = ["orig_match_id", "team_id", "removed_player_id"] + [c for c in lpo.DESCRIPTORS if c in t.columns]
    out = t[cols].rename(columns={"orig_match_id": "match_id"})
    tmp = f.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(f)
    return idx, time.time() - t0


def stage_lpo(workers: int = 14):
    from concurrent.futures import ProcessPoolExecutor
    LPO_DIR.mkdir(parents=True, exist_ok=True)
    m = roles.allowed_matches().sort_values(["date", "match_id"])
    mids = [int(x) for x in m.match_id]
    chunks = [(i, mids[j:j + CHUNK]) for i, j in enumerate(range(0, len(mids), CHUNK))]
    todo = [c for c in chunks if not (LPO_DIR / f"chunk_{c[0]:04d}.parquet").exists()]
    log(f"LPO: {len(chunks)} chunks, {len(todo)} to do, {workers} workers")
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, sec in pool.map(_lpo_chunk, todo):
            done += 1
            if done % 10 == 0 or done == len(todo):
                el = time.time() - t0
                log(f"  {done}/{len(todo)} chunks ({el / 60:.1f} min, ~{el / done * (len(todo) - done) / 60:.1f} min left)")
    (OUT / "lpo_status.json").write_text(json.dumps({"chunks": len(chunks), "matches": len(mids),
                                                      "finished": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")


def load_lpo() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted(LPO_DIR.glob("chunk_*.parquet"))], ignore_index=True)


# ------------------------------------------------------------------------------------- LPO axes + ratings
def frozen_axes():
    """Refit the frozen factor model (deterministic: same data, same seed) and check it reproduces the stored axes.
    Returns (fit result, column map: axis -> (fa column, sign), team-match frame)."""
    import style_axes as sx
    t = sx.load_team_match()
    r = sx.fit_axes(t)
    stored = pd.read_parquet(cl.OUT / "style_axes.parquet")
    X = sx.transform(t, r["used"])
    Z = ((X - r["mean"]) / r["sd"]).fillna(0.0)
    raw = r["fa"].transform(Z.values)
    s = t[["match_id", "team_id"]].merge(stored, on=["match_id", "team_id"], how="left")
    cmap = {}
    for a in AXES:
        best = min(((i, sg) for i in range(raw.shape[1]) for sg in (1, -1)),
                   key=lambda c: np.nanmax(np.abs(raw[:, c[0]] * c[1] - s[a].values)))
        cmap[a] = best
        err = np.nanmax(np.abs(raw[:, best[0]] * best[1] - s[a].values))
        assert err < 1e-6, f"refitted factor model does not reproduce {a} (max diff {err})"
    return r, cmap, t


def project(df: pd.DataFrame, r: dict, cmap: dict) -> pd.DataFrame:
    import style_axes as sx
    X = sx.transform(df, r["used"])
    Z = ((X - r["mean"]) / r["sd"]).fillna(0.0)
    raw = r["fa"].transform(Z.values)
    return pd.DataFrame({a: raw[:, i] * sg for a, (i, sg) in cmap.items()}, index=df.index)


def lpo_axis_scores() -> pd.DataFrame:
    """Axis scores of each team-match with one player removed (descriptors from context_lpo; phase shares, which
    context_lpo does not rebuild, kept at their full-match values)."""
    r, cmap, t = frozen_axes()
    L = load_lpo()
    full = L[L.removed_player_id == -1]
    rem = L[L.removed_player_id != -1].copy()
    desc = [c for c in lpo.DESCRIPTORS if c in L.columns]
    base = t.set_index(["match_id", "team_id"])
    rows = base.loc[list(zip(rem.match_id, rem.team_id))].reset_index()
    for c in desc:
        if c in rows.columns:
            rows[c] = rem[c].values
    ax_lpo = project(rows, r, cmap)
    ax_full = project(t, r, cmap).assign(match_id=t.match_id.values, team_id=t.team_id.values)
    out = rem[["match_id", "team_id", "removed_player_id"]].rename(columns={"removed_player_id": "player_id"}).reset_index(drop=True)
    out = out.merge(ax_full, on=["match_id", "team_id"], how="left")
    for a in AXES:
        out[f"{a}_lpo"] = ax_lpo[a].values
        out[f"d_{a}"] = out[f"{a}_lpo"] - out[a]
    # recomputed full rows equal the stored descriptors (checked per chunk in tests); record the check here too
    chk = full.merge(t[["match_id", "team_id"] + desc], on=["match_id", "team_id"], suffixes=("", "_t"))
    diff = max(float(np.nanmax(np.abs(chk[c].astype(float) - chk[f"{c}_t"].astype(float)))) for c in desc)
    return out, diff


def lpo_prematch(dax: pd.DataFrame) -> pd.DataFrame:
    """Frozen style-rating filter, axes 1-5: the pre-match own-team rating with the player's actions removed from
    every earlier match the player played. The filter mean is affine in the observations with gains that do not
    depend on them, so each player's change is carried as one extra column of a perturbation matrix through one
    pass of the filter (identical to rerunning the filter per player)."""
    import style_ratings as sr
    settings, h = sr.settings_and_hash()
    t = sr.load_frame()
    pre = pd.read_parquet(cl.OUT / "style_ratings_prematch.parquet")
    players = sorted(set(dax.player_id))
    pcol = {p: i for i, p in enumerate(players)}
    rowix = {(m, tm): i for i, (m, tm) in enumerate(zip(t.match_id, t.team_id))}
    rec = []
    for a in AXES:
        cfg = settings["metrics"][a]
        S = sr.Setup(t, a, scale=tuple(cfg["scale"]))
        hp = sr.unpack(cfg["theta"]["full"], True, True)
        Dy = np.zeros((len(t), len(players)))
        ri = np.array([rowix[(m, tm)] for m, tm in zip(dax.match_id, dax.team_id)])
        pi = np.array([pcol[p] for p in dax.player_id])
        Dy[ri, pi] = dax[f"d_{a}"].values / S.sd
        by_row: dict = {}
        for k, (r_, p_) in enumerate(zip(ri, pi)):
            by_row.setdefault(r_, []).append((k, p_))
        a_lpo = np.full(len(dax), np.nan)
        a_full = np.full(len(dax), np.nan)
        res = _run_perturbed(S, hp, Dy, by_row, a_lpo, a_full) * S.sd       # stored ratings are in raw units
        a_lpo, a_full = a_lpo * S.sd, a_full * S.sd
        chk = pre[pre.metric == a][["match_id", "team_id", "a_mean"]]
        cmp = t[["match_id", "team_id"]].assign(a=res).merge(chk, on=["match_id", "team_id"])
        err = float(np.nanmax(np.abs(cmp.a - cmp.a_mean)))
        assert err < 1e-8, f"filter rerun does not reproduce stored pre-match {a} ({err})"
        rec.append(pd.DataFrame({f"own_{a}_lpo": a_lpo, f"own_{a}_full": a_full}))
    out = pd.concat([dax[["match_id", "team_id", "player_id"]].reset_index(drop=True)] + rec, axis=1)
    return out, h


def _run_perturbed(S, hp, Dy, by_row, a_lpo, a_full):
    import style_ratings as sr
    N, D = S.N, S.dim
    NS = sr.N_STATIC
    x = np.zeros(D)
    P = np.zeros((D, D))
    st = np.arange(NS)
    P[st, st] = sr.DIFFUSE
    A = NS + np.arange(N)
    B = NS + N + np.arange(N)
    P[A, A] = hp["v0_a"]
    use_b = hp["opponent"] and not S.zero_sum
    P[B, B] = hp["v0_b"] if use_b else 0.0
    Xp = np.zeros((D, Dy.shape[1]))
    a_rows = np.full(len(S.y), np.nan)
    cur = None
    for mid, rows in zip(S.match_ids, S.rows):
        season = S.season[rows[0]]
        F, c, Q = np.ones(D), np.zeros(D), np.zeros(D)
        if season != cur:
            if cur is not None:
                f = 1 - hp["s"]
                F[A] = f
                Q[A] = (1 - f * f) * hp["v0_a"]
                if use_b:
                    F[B] = f
                    Q[B] = (1 - f * f) * hp["v0_b"]
                for k in S.promoted.get(season, set()):
                    F[NS + k], c[NS + k], Q[NS + k] = 0.0, hp["m_p"], hp["v_p"]
                    if use_b:
                        F[NS + N + k], Q[NS + N + k] = 0.0, hp["v0_b"]
            cur = season
        for r_ in rows:
            Q[NS + S.team[r_]] += hp["q_a"]
            if use_b:
                Q[NS + N + S.team[r_]] += hp["q_b"]
        x = F * x + c
        Xp = F[:, None] * Xp                                   # the constant c is not perturbed
        P = P * F[:, None] * F[None, :]
        P[np.diag_indices(D)] += Q
        for r_ in rows:                                        # pre-match: before this match's update
            ia = NS + S.team[r_]
            a_rows[r_] = x[ia]
            for k, p_ in by_row.get(r_, []):
                a_full[k] = x[ia]
                a_lpo[k] = x[ia] + Xp[ia, p_]
        H = np.zeros((len(rows), D))
        for k, r_ in enumerate(rows):
            H[k, 0] = 1.0
            H[k, 1] = S.home[r_]
            H[k, 2:6] = S.z[r_]
            H[k, NS + S.team[r_]] += 1.0
            if use_b:
                H[k, NS + N + S.opp[r_]] += 1.0
        yv = S.y[rows]
        ok = ~np.isnan(yv)
        if ok.any():
            H, rr = H[ok], rows[ok]
            PH = P @ H.T
            Sm = H @ PH + hp["r"] * np.eye(len(rr))
            K = np.linalg.solve(Sm, PH.T).T
            x = x + K @ (yv[ok] - H @ x)
            Xp = Xp + K @ (Dy[rr] - H @ Xp)
            P = P - K @ PH.T
            P = 0.5 * (P + P.T)
    return a_rows


def stage_axes():
    dax, diff = lpo_axis_scores()
    log(f"LPO full-match rows vs stored descriptors: max diff {diff:.3g}")
    pre, h = lpo_prematch(dax)
    dax.to_parquet(OUT / "lpo_axes_team_match.parquet", index=False)
    pre.to_parquet(OUT / "lpo_prematch_own_style.parquet", index=False)
    summ = {"style_ratings_settings_sha256": h, "full_rows_max_diff": diff,
            "team_match_axis_mean_abs_change": {a: float(dax[f"d_{a}"].abs().mean()) for a in AXES},
            "team_match_axis_sd": {a: float(dax[a].std()) for a in AXES},
            "prematch_rating_mean_abs_change": {a: float((pre[f"own_{a}_lpo"] - pre[f"own_{a}_full"]).abs().mean())
                                                for a in AXES},
            "prematch_rating_sd": {a: float(pre[f"own_{a}_full"].std()) for a in AXES},
            "n_player_matches": int(len(dax))}
    (OUT / "lpo_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    log(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------- frame
SHRINK = 5.0          # pseudo-matches for season-to-date means (anchor: previous-season team mean, else dev league mean)
TARGET_CF = 8         # roles-v1 role 8 = target centre-forward (draft name)
OWN_DESC = {          # screen candidate -> (descriptor(s), transform); pre-match season-to-date, leave-player-out
    "own_tempo": "tempo", "own_pressing": "log_ppda", "own_field_tilt": "field_tilt", "own_width": "width",
    "own_crossing": "crosses_per_entry", "own_block_height": "block_height_mix_m",
    "own_offside_trap": "sqrt_offside_trap_usage"}


def derived_desc(d: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame(index=d.index)
    o["tempo"] = d.passes_per_possession / d.seconds_per_possession.where(d.seconds_per_possession > 0) * 60
    o["log_ppda"] = np.log(d.ppda.astype(float).clip(lower=0.5))
    o["field_tilt"] = d.field_tilt.astype(float)
    o["width"] = 1 - d.attacks_centre_share.astype(float)
    o["crosses_per_entry"] = d.crosses_per_entry.astype(float)
    o["block_height_mix_m"] = d.block_height_mix_m.astype(float)
    o["sqrt_offside_trap_usage"] = np.sqrt(d.offside_trap_usage.astype(float).clip(lower=0))
    return o


def season_to_date(team_rows: pd.DataFrame, cols: list, player_delta: pd.DataFrame | None) -> pd.DataFrame:
    """Shrunk season-to-date means of `cols` from each team's EARLIER matches of the season.
    team_rows: one row per team-match (season, date, match_id, team_id, cols). Returns per team-match the full-data
    prior sum / count and the anchor; player_delta (player_id, team_id, match_id, d_<col>) gives the LPO correction."""
    t = team_rows.sort_values(["team_id", "season", "date", "match_id"]).copy()
    g = t.groupby(["team_id", "season"])
    for c in cols:
        v = t[c].fillna(t.loc[t.season.isin(DEV), c].mean())
        t[f"S_{c}"] = v.groupby([t.team_id, t.season]).cumsum() - v
    t["n_prior"] = g.cumcount()
    seasons = sorted(t.season.unique())
    tm = t.groupby(["team_id", "season"])[cols].mean()
    dev_mean = t[t.season.isin(DEV)][cols].mean()
    for c in cols:
        prev = [tm[c].get((tid, seasons[seasons.index(s) - 1]), np.nan) if seasons.index(s) > 0 else np.nan
                for tid, s in zip(t.team_id, t.season)]
        t[f"A_{c}"] = pd.Series(prev, index=t.index).fillna(dev_mean[c])
    return t


def lpo_prior_correction(dl: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Per (player, team, match): sum over the player's EARLIER matches with that team in the season of (lpo - full)."""
    d = dl.sort_values(["player_id", "team_id", "season", "date", "match_id"]).copy()
    for c in cols:
        x = d[f"d_{c}"].fillna(0.0)
        d[f"C_{c}"] = x.groupby([d.player_id, d.team_id, d.season]).cumsum() - x
    return d[["player_id", "team_id", "match_id"] + [f"C_{c}" for c in cols]]


def game_state_minutes() -> pd.DataFrame:
    """Per team-match and event minute: leading / trailing / man up / man down (from the pv-v1 action states)."""
    a = pd.read_parquet(ROOT / "data" / "model" / "pv_v1" / "actions.parquet",
                        columns=["match_id", "team_id", "minute", "score_diff", "players_for", "players_against", "action_seq"])
    a = a.sort_values(["match_id", "action_seq"])
    teams = a.groupby("match_id").team_id.unique()
    rows = []
    for mid, g in a.groupby("match_id", sort=False):
        for tm in teams[mid]:
            own = g.team_id.values == tm
            sd = np.where(own, g.score_diff.values, -g.score_diff.values)
            pdiff = np.where(own, g.players_for.values - g.players_against.values,
                             g.players_against.values - g.players_for.values)
            mn = g.minute.values
            last = pd.DataFrame({"minute": mn, "sd": sd, "pd": pdiff}).groupby("minute").last()
            grid = last.reindex(range(0, int(mn.max()) + 2)).ffill().fillna(0)
            rows.append(pd.DataFrame({"match_id": mid, "team_id": tm, "minute": grid.index, "lead": grid.sd > 0,
                                      "trail": grid.sd < 0, "up": grid.pd > 0, "down": grid.pd < 0}))
    return pd.concat(rows, ignore_index=True)


def player_state_shares(pm: pd.DataFrame, gs: pd.DataFrame) -> pd.DataFrame:
    out = []
    G = {k: g for k, g in gs.groupby(["match_id", "team_id"])}
    for r in pm[["match_id", "team_id", "player_id", "minute_on", "minute_off"]].itertuples(index=False):
        g = G.get((r.match_id, r.team_id))
        if g is None or pd.isna(r.minute_on):
            out.append((np.nan,) * 4)
            continue
        w = g[(g.minute >= r.minute_on) & (g.minute < max(r.minute_off, r.minute_on + 1))]
        out.append((w.lead.mean(), w.trail.mean(), w.up.mean(), w.down.mean()) if len(w) else (0.0,) * 4)
    return pd.DataFrame(out, columns=["leading", "trailing", "man_up", "man_down"], index=pm.index)


def outcomes(units: pd.DataFrame) -> pd.DataFrame:
    """Outcomes (1)-(6) per player-match (totals; per-90 scaling below)."""
    import pv_v11 as pv
    av = pd.read_parquet(pv.OUT / "action_values.parquet", columns=["match_id", "player_id", "team_id", "type", "rating_value"])
    av = av[av.player_id.notna()].copy()
    av["player_id"] = av.player_id.astype("int64")
    fam = av.type.map(pv.FAMILY)
    k = ["match_id", "player_id"]
    o = av.groupby(k).rating_value.sum().rename("rv_total").to_frame()
    o["rv_pass_total"] = av[fam == "passing"].groupby(k).rating_value.sum()
    o["rv_carry_total"] = av[fam.isin(["carrying", "dribbling"])].groupby(k).rating_value.sum()
    xp = pd.read_parquet(ROOT / "data" / "model" / "xpass_passes.parquet", columns=["event_uid", "match_id", "player_id", "completed"])
    pr = pd.read_parquet(ROOT / "data" / "model" / "xpass_v1" / "xpass_predictions.parquet", columns=["event_uid", "xpass"])
    xp = xp.merge(pr, on="event_uid", how="inner")
    xp["player_id"] = xp.player_id.astype("int64")
    g = xp.groupby(k).agg(xp_passes=("completed", "size"), xp_completed=("completed", "sum"), xp_expected=("xpass", "sum"))
    o = o.join(g, how="outer")
    sh = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "match_id", "player_id",
                                                                                 "assist_player_id", "is_penalty"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    sh = sh.merge(xg, on="event_uid", how="inner")
    sh = sh[~sh.is_penalty.astype(bool)]
    npxg = sh.groupby(["match_id", sh.player_id.astype("int64")]).xg.sum().rename("npxg")
    npxg.index.names = k
    a = sh[sh.assist_player_id.notna()]
    xa = a.groupby(["match_id", a.assist_player_id.astype("int64")]).xg.sum().rename("xa")
    xa.index.names = k
    o = o.join(npxg, how="outer").join(xa, how="outer")
    de = pd.read_parquet(cl.OUT / "player_match_def_adjusted.parquet")
    adj = [c for c in de.columns if c.endswith("_adj")]
    de["def_adj"] = de[adj].sum(1)
    de["player_id"] = de.player_id.astype("int64")
    o = o.join(de.set_index(k).def_adj, how="outer")
    o = o.reset_index()
    u = units.merge(o, on=k, how="left")
    for c in ["rv_total", "rv_pass_total", "rv_carry_total", "npxg", "xa", "def_adj", "xp_passes", "xp_completed", "xp_expected"]:
        u[c] = u[c].fillna(0.0)
    per90 = 90.0 / u.minutes
    u["y1_rating_p90"] = u.rv_total * per90
    u["y2_pass_p90"] = u.rv_pass_total * per90
    u["y3_carry_p90"] = u.rv_carry_total * per90
    u["y4_pcoe_p100"] = np.where(u.xp_passes > 0, (u.xp_completed - u.xp_expected) / u.xp_passes.clip(lower=1) * 100, np.nan)
    u["y5_npxg_xa_p90"] = (u.npxg + u.xa) * per90
    u["y6_def_adj_p90"] = u.def_adj * per90
    return u


def stage_frame():
    import style_axes as sx
    allowed = roles.allowed_matches()
    pm = pd.read_parquet(cl.CLEAN / "player_tables" / "player_match.parquet")
    pm = pm[pm.match_id.isin(set(allowed.match_id))].copy()
    pm["player_id"] = pm.player_id.astype("int64")
    pm["season"] = pm.match_id.map(allowed.set_index("match_id").season)
    pm["date"] = pd.to_datetime(pm.date)
    mt = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id", "start_time", "start_date"])
    pm = pm.merge(mt, on="match_id", how="left")
    pm["home"] = (pm.team_id == pm.home_team_id).astype(int)
    pm["opponent_id"] = np.where(pm.home == 1, pm.away_team_id, pm.home_team_id).astype("int64")
    pm["kickoff"] = pd.to_datetime(pm.start_time.fillna(pm.start_date))
    gk = pd.read_parquet(ROOT / "data" / "roles" / "goalkeepers.parquet")
    pm["is_gk_unit"] = pm.set_index(["season", "player_id", "team_id"]).index.isin(
        gk.set_index(["season", "player_id", "team_id"]).index)
    pm = pm[(pm.position != "GK") & ~pm.is_gk_unit].copy()
    # role and depth (roles-v1 season unit)
    sm = pd.read_parquet(ROOT / "data" / "roles" / "season_memberships.parquet")
    dev_u = sm[sm.season.isin(DEV)]
    dm, ds = dev_u.onball_mean_x.mean(), dev_u.onball_mean_x.std()
    sm["depth"] = (sm.onball_mean_x - dm) / ds
    pm = pm.merge(sm[["season", "player_id", "team_id", "role", "depth", "onball_mean_x"]], on=["season", "player_id", "team_id"], how="left")
    # game state shares
    log("game-state minutes")
    gs = game_state_minutes()
    pm[["leading", "trailing", "man_up", "man_down"]] = player_state_shares(pm, gs).values
    # opponent pre-match style and own pre-match style (full and LPO)
    pre = pd.read_parquet(cl.OUT / "style_ratings_prematch.parquet")
    for a in AXES:
        p = pre[pre.metric == a][["match_id", "team_id", "a_mean"]]
        pm = pm.merge(p.rename(columns={"team_id": "opponent_id", "a_mean": f"opp_{a}"}), on=["match_id", "opponent_id"], how="left")
    own = pd.read_parquet(OUT / "lpo_prematch_own_style.parquet")
    pm = pm.merge(own, on=["match_id", "team_id", "player_id"], how="left")
    # identification check: opponent-induced part (mean opp_b_mean over the team's earlier matches of the season)
    for a in AXES:
        p = pre[pre.metric == a][["season", "match_id", "team_id", "date", "opp_b_mean"]].sort_values(["team_id", "season", "date", "match_id"])
        cs = p.groupby(["team_id", "season"]).opp_b_mean.cumsum() - p.opp_b_mean
        n = p.groupby(["team_id", "season"]).cumcount()
        p[f"own_{a}_oppinduced"] = np.where(n > 0, cs / n.clip(lower=1), 0.0)
        pm = pm.merge(p[["match_id", "team_id", f"own_{a}_oppinduced"]], on=["match_id", "team_id"], how="left")
    # ---- screen candidates
    log("screen candidates")
    L = load_lpo()
    full = L[L.removed_player_id == -1].drop(columns="removed_player_id")
    rem = L[L.removed_player_id != -1].rename(columns={"removed_player_id": "player_id"})
    dfull = pd.concat([full[["match_id", "team_id"]], derived_desc(full)], axis=1)
    drem = pd.concat([rem[["match_id", "team_id", "player_id"]], derived_desc(rem)], axis=1)
    dcols = list(OWN_DESC.values())
    # counter share (phases v1.5, full data; phases are not rebuilt without the player)
    ph = pd.read_parquet(cl.OUT / "possession_phases_v1_5.parquet", columns=["match_id", "team_id", "phase_v1_5"])
    cshare = ph.assign(c=ph.phase_v1_5.eq("counter")).groupby(["match_id", "team_id"]).c.mean().rename("counter_share").reset_index()
    dfull = dfull.merge(cshare, on=["match_id", "team_id"], how="left")
    ax = pd.read_parquet(OUT / "lpo_axes_team_match.parquet")
    axfull = ax.drop_duplicates(["match_id", "team_id"])[["match_id", "team_id"] + AXES]
    dfull = dfull.merge(axfull, on=["match_id", "team_id"], how="left")
    info = pm.drop_duplicates(["match_id", "team_id"])[["match_id", "team_id", "season", "date"]]
    team_rows = dfull.merge(info, on=["match_id", "team_id"], how="inner")
    cols = dcols + ["counter_share"] + AXES
    T = season_to_date(team_rows, cols, None)
    dl = drem.merge(dfull[["match_id", "team_id"] + dcols], on=["match_id", "team_id"], suffixes=("", "_full"))
    for c in dcols:
        dl[f"d_{c}"] = dl[c] - dl[f"{c}_full"]
    axd = ax[["match_id", "team_id", "player_id"] + [f"d_{a}" for a in AXES]]
    dl = dl.merge(axd, on=["match_id", "team_id", "player_id"], how="left")
    dl = dl.merge(info, on=["match_id", "team_id"], how="inner")
    lcols = dcols + AXES
    C = lpo_prior_correction(dl, lcols)
    pm = pm.merge(T[["match_id", "team_id", "n_prior"] + [f"S_{c}" for c in cols] + [f"A_{c}" for c in cols]],
                  on=["match_id", "team_id"], how="left")
    pm = pm.merge(C, on=["player_id", "team_id", "match_id"], how="left")
    for c in cols:
        corr = pm[f"C_{c}"].fillna(0.0) if c in lcols else 0.0
        pm[f"std_{c}"] = (pm[f"S_{c}"] + corr + SHRINK * pm[f"A_{c}"]) / (pm.n_prior + SHRINK)
    for k, c in OWN_DESC.items():
        pm[k] = pm[f"std_{c}"]
    pm["own_counter_share"] = pm["std_counter_share"]
    # archetype: frozen GMM on the season-to-date (LPO) axis means
    r, cmap, _ = frozen_axes()
    Zts = (pm[[f"std_{a}" for a in AXES]].values - r["ts_mean"].values) / r["ts_sd"].values
    pm["own_archetype"] = r["gmm"].predict(np.nan_to_num(Zts)).astype(int)
    # teammates' rating per 90 in the match (excluding the player; concurrent, not pre-match)
    import pv_v11 as pv
    av = pd.read_parquet(pv.OUT / "action_values.parquet", columns=["match_id", "team_id", "player_id", "rating_value"])
    tt = av.groupby(["match_id", "team_id"]).rating_value.sum().rename("team_rv")
    pm = pm.merge(tt.reset_index(), on=["match_id", "team_id"], how="left")
    prv = av[av.player_id.notna()].assign(player_id=lambda d: d.player_id.astype("int64")).groupby(
        ["match_id", "player_id"]).rating_value.sum().rename("own_rv")
    pm = pm.merge(prv.reset_index(), on=["match_id", "player_id"], how="left")
    pm["mates_rating_p90"] = (pm.team_rv - pm.own_rv.fillna(0)) * 90 / pm.match_length
    # a roles-v1 target centre-forward (another player) started
    st = pm[pm.started.astype(bool)][["match_id", "team_id", "player_id", "role"]]
    cf = st[st.role == TARGET_CF].groupby(["match_id", "team_id"]).player_id.apply(set).rename("cf_set")
    pm = pm.merge(cf.reset_index(), on=["match_id", "team_id"], how="left")
    pm["target_cf_started"] = [int(isinstance(s, set) and len(s - {p}) > 0) for s, p in zip(pm.cf_set, pm.player_id)]
    pm = pm.drop(columns="cf_set")
    # opponent strength: shrunk mean of the opponent's earlier npxG difference (all earlier allowed matches)
    tx = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet", columns=["match_id", "team_id", "npxg_for", "npxg_against"])
    tx = tx.merge(pm.drop_duplicates(["match_id", "team_id"])[["match_id", "team_id", "kickoff"]], on=["match_id", "team_id"], how="inner")
    tx = tx.sort_values(["team_id", "kickoff", "match_id"])
    tx["d"] = tx.npxg_for - tx.npxg_against
    tx["S"] = tx.groupby("team_id").d.transform(lambda s: s.rolling(38, min_periods=1).sum().shift(1)).fillna(0.0)
    tx["n"] = tx.groupby("team_id").cumcount().clip(upper=38)
    tx["opp_strength"] = tx.S / (tx.n + SHRINK)
    pm = pm.merge(tx[["match_id", "team_id", "opp_strength"]].rename(columns={"team_id": "opponent_id"}),
                  on=["match_id", "opponent_id"], how="left")
    # rest, recent load (allowed Premier League matches only: other competitions are not in the data)
    allpm = pd.read_parquet(cl.CLEAN / "player_tables" / "player_match.parquet", columns=["match_id", "player_id", "date", "minutes"])
    allpm = allpm[allpm.match_id.isin(set(allowed.match_id)) & (allpm.minutes > 0)].copy()
    allpm["player_id"] = allpm.player_id.astype("int64")
    allpm["date"] = pd.to_datetime(allpm.date)
    allpm = allpm.sort_values(["player_id", "date"])
    allpm["prev_date"] = allpm.groupby("player_id").date.shift(1)
    allpm["days_rest"] = ((allpm.date - allpm.prev_date).dt.days).clip(upper=14).fillna(14)
    load7 = []
    for pid, g in allpm.groupby("player_id"):
        d, m_ = g.date.values, g.minutes.values
        for i in range(len(g)):
            lo = d[i] - np.timedelta64(7, "D")
            load7.append(m_[(d >= lo) & (d < d[i])].sum())
    allpm["minutes_prev7"] = load7
    pm = pm.merge(allpm[["match_id", "player_id", "days_rest", "minutes_prev7"]], on=["match_id", "player_id"], how="left")
    # matches since a manager change (cap 10; a manager already in post at the team's first match in the data = 10)
    mg = pd.read_parquet(cl.OUT / "manager_by_match.parquet", columns=["match_id", "team_id", "date", "manager"])
    mg["date"] = pd.to_datetime(mg.date)
    mg = mg.sort_values(["team_id", "date", "match_id"])
    first = mg.groupby("team_id").cumcount() == 0
    spell = (mg.manager != mg.groupby("team_id").manager.shift(1)).cumsum()
    since = mg.groupby(spell).cumcount()
    started_at_first = first.groupby(spell).transform("max")
    mg["since_manager_change"] = np.where(started_at_first, 10, since.clip(upper=10))
    pm = pm.merge(mg[["match_id", "team_id", "since_manager_change"]], on=["match_id", "team_id"], how="left")
    # outcomes
    log("outcomes")
    pm = outcomes(pm)
    pm["dev"] = pm.season.isin(DEV)
    pm["unit"] = (pm.minutes >= 30) & pm.role.notna()
    keep = [c for c in pm.columns if not c.startswith(("S_", "A_", "C_", "std_")) and c not in
            ("home_team_id", "away_team_id", "start_time", "start_date", "is_gk_unit")]
    pm = pm[keep]
    pm.to_parquet(OUT / "player_match_frame.parquet", index=False)
    log(f"frame: {len(pm)} outfield player-matches, units (>=30 min with a roles-v1 season role): {int(pm.unit.sum())} "
        f"(dev {int((pm.unit & pm.dev).sum())}, 2026-27 {int((pm.unit & ~pm.dev).sum())})")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "lpo":
        stage_lpo(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    elif st == "axes":
        stage_axes()
    elif st == "frame":
        stage_frame()
    else:
        print(__doc__)
