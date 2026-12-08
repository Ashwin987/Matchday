"""v4 Part F (exploratory, Analyst view only): player numbers by his team's game state, raw and game-state-adjusted per 90.

    python src/game_state_players.py

Unit: (season, player_id, team_id) with 900+ minutes. His minutes in each cell (display state x minute bucket, his team's point of
view) = his on-pitch elapsed interval intersected with the team's timeline. Metrics (all by player_id): shots and npxG (xg-v1.2,
non-penalty), npxG per shot, xA (npxG of shots he assisted), turnover cost (turnover-danger expected npxG conceded, counted
turnovers), risky passes (through balls, crosses and passes into the box, open play), value gained (pv-v1.2 positive action values).
Adjusted per 90 = sum_c W_c * v_hat_c with the registered fallback rule (>= 45 minutes in the cell, else the state + league offset,
else overall + league offset); W_c = league share of team-minutes in each cell (development matches); league cell values pooled over
all players. npxG per shot (adjusted) = adjusted npxG / adjusted shots. 90% ranges: bootstrap of his matches, 1000 resamples.
Changes no PAR, OVR, card, summary or bargain. Outputs: data/teams_v4/player_game_state.parquet (+ _cells, _summary.json).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state as gs  # noqa: E402
import game_state_teams as gt  # noqa: E402

ROOT = gs.ROOT
OUT = gt.OUT
MIN_MINUTES = 900
B = 1000
STATES3 = gt.STATES3
SIDX = {s: i for i, s in enumerate(STATES3)}
COUNTS = ["shots", "npxg", "xa", "turnover_cost", "risky_passes", "value_gained"]
METRICS = ["shots_p90", "npxg_p90", "npxg_per_shot", "xa_p90", "turnover_cost_p90", "risky_passes_p90", "value_gained_p90"]
LABELS = {"shots_p90": "Shots per 90 (excl. penalties)", "npxg_p90": "npxG per 90", "npxg_per_shot": "npxG per shot",
          "xa_p90": "xA per 90", "turnover_cost_p90": "Turnover cost per 90", "risky_passes_p90": "Risky passes per 90",
          "value_gained_p90": "Value gained per 90"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def event_cells() -> pd.DataFrame:
    e = pd.read_parquet(gs.OUT / "events_state.parquet", columns=["event_uid", "match_id", "minute_bucket", "home_team_id", "home_goal_diff"])
    e["bucket"] = e.minute_bucket.map({b: i for i, b in enumerate(gs.BUCKETS)}).astype(int)
    return e.drop(columns="minute_bucket")


def with_cell(d: pd.DataFrame, ec: pd.DataFrame, uid="event_uid") -> pd.DataFrame:
    d = d.merge(ec.rename(columns={"event_uid": uid}), on=[uid] + (["match_id"] if "match_id" in d else []), how="inner")
    gd = np.where(d.team_id == d.home_team_id, d.home_goal_diff, -d.home_goal_diff)
    d["cix"] = pd.Series(gs.state3(gd)).map(SIDX).values * 6 + d.bucket.values
    return d


def player_events(ec: pd.DataFrame) -> pd.DataFrame:
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["match_id", "event_uid", "player_id", "team_id", "assist_player_id", "is_penalty"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    s = xs.merge(xg, on="event_uid")
    s = s[~s.is_penalty.astype(bool)].astype({"player_id": "int64", "team_id": "int64"})
    s = with_cell(s, ec)
    parts = [s.assign(shots=1.0, npxg=s.xg)[["match_id", "player_id", "team_id", "cix", "shots", "npxg"]]]
    a = s[s.assist_player_id.notna()].copy()
    a["player_id"] = a.assist_player_id.astype("int64")
    parts.append(a.assign(xa=a.xg)[["match_id", "player_id", "team_id", "cix", "xa"]])
    T = pd.read_parquet(ROOT / "data" / "turnover_danger" / "turnovers.parquet", columns=["event_uid", "match_id", "team_id", "player_id", "counted"])
    T = T[T.counted & T.player_id.notna()]
    Pr = pd.read_parquet(ROOT / "data" / "turnover_danger" / "predictions.parquet", columns=["event_uid", "exp_xg_a"])
    T = T.merge(Pr, on="event_uid").astype({"player_id": "int64", "team_id": "int64"})
    T = with_cell(T, ec)
    parts.append(T.assign(turnover_cost=T.exp_xg_a)[["match_id", "player_id", "team_id", "cix", "turnover_cost"]])
    import system_fit_risk as sr
    X = sr.risky_passes().astype({"team_id": "int64"})
    X = with_cell(X[["event_uid", "match_id", "player_id", "team_id"]], ec)
    parts.append(X.assign(risky_passes=1.0)[["match_id", "player_id", "team_id", "cix", "risky_passes"]])
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet", columns=["event_uid", "match_id", "team_id", "player_id", "rating_value"])
    av = av[av.player_id.notna()].copy()
    av["base_uid"] = av.event_uid.str.replace(r"^carry_", "", regex=True)
    av = av.drop(columns="event_uid").astype({"player_id": "int64", "team_id": "int64"})
    av = with_cell(av, ec.rename(columns={"event_uid": "base_uid"}), uid="base_uid")
    parts.append(av.assign(value_gained=av.rating_value.clip(lower=0))[["match_id", "player_id", "team_id", "cix", "value_gained"]])
    P = pd.concat(parts, ignore_index=True).fillna(0.0)
    return P.groupby(["match_id", "player_id", "team_id", "cix"])[COUNTS].sum().reset_index()


def player_minutes() -> pd.DataFrame:
    pm = pd.read_parquet(gs.cl.CLEAN / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "player_id", "player_name", "team_id", "team", "minute_on", "minute_off", "minutes"])
    pm = pm[pm.minutes > 0].copy()
    pm["player_id"] = pm.player_id.astype("int64")
    tl = pd.read_parquet(gs.OUT / "timeline.parquet")
    ev = pd.read_parquet(gs.cl.CLEAN / "events_all.parquet", columns=["match_id", "type", "period", "minute", "second"], filters=[("type", "==", "End")])
    ends = gs.bpt.half_ends(ev)
    mt = pd.read_parquet(gs.cl.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id"])
    home = mt.set_index("match_id").home_team_id
    h1 = pm.match_id.map(ends.h1_end).astype(float)
    to_el = lambda m: np.where(m <= 45, m, h1 + (m - 45))  # noqa: E731   (as context_layer.shape_frames)
    pm["on_s"] = to_el(pm.minute_on.astype(float)) * 60
    length = pm.match_id.map(ends.match_length).astype(float) * 60
    off = pm.minute_off.astype(float)
    pm["off_s"] = np.where(off.isna(), length, np.minimum(to_el(off.fillna(0)) * 60, length))
    out = []
    for mid, g in pm.groupby("match_id"):
        seg = tl[tl.match_id == mid]
        hh = int(home[mid])
        for r in g.itertuples():
            ov = (np.minimum(seg.end_s.values, r.off_s) - np.maximum(seg.start_s.values, r.on_s)).clip(min=0) / 60
            if ov.sum() <= 0:
                continue
            gd = (seg.home_goals - seg.away_goals).values * (1 if r.team_id == hh else -1)
            cix = pd.Series(gs.state3(gd)).map(SIDX).values * 6 + seg.bucket.values
            for c, m in zip(cix[ov > 0], ov[ov > 0]):
                out.append((r.season, mid, r.player_id, r.team_id, c, m))
    d = pd.DataFrame(out, columns=["season", "match_id", "player_id", "team_id", "cix", "minutes"])
    return d.groupby(["season", "match_id", "player_id", "team_id", "cix"], as_index=False).minutes.sum(), pm


def values(C: np.ndarray) -> np.ndarray:
    """C[..., 7] = minutes + 6 counts -> per-90 values (7 metrics incl. npxG per shot)."""
    m = C[..., 0]
    safe = np.where(m > 0, m, 1)
    p90 = [np.where(m > 0, 90 * C[..., 1 + i] / safe, np.nan) for i in range(len(COUNTS))]
    sh = C[..., 1]
    nps = np.where(sh > 0, C[..., 2] / np.where(sh > 0, sh, 1), np.nan)
    return np.stack([p90[0], p90[1], nps, p90[2], p90[3], p90[4], p90[5]], axis=-1)


def adjusted(P: np.ndarray, Wc: np.ndarray, league: np.ndarray) -> np.ndarray:
    """P: (..., 18, 7) pooled. Returns adjusted per-90 values (..., 7); npxG per shot from adjusted npxG / shots."""
    sidx = np.repeat(np.arange(3), 6)
    tot = P.sum(axis=-2)
    S = P.reshape(P.shape[:-2] + (3, 6, P.shape[-1])).sum(axis=-2)
    vc, vs, vo = values(P), values(S), values(tot)
    lc, ls, lo = values(league), values(league.reshape(3, 6, -1).sum(axis=1)), values(league.sum(axis=0))
    mc, ms = P[..., 0], S[..., 0]
    st = vs[..., sidx, :] + (lc - ls[sidx])
    al = vo[..., None, :] + (lc - lo)
    use_c = (mc >= 45.0)[..., None] & np.isfinite(vc)
    use_s = (ms[..., sidx] >= 45.0)[..., None] & np.isfinite(st)
    vh = np.where(use_c, vc, np.where(use_s, st, al))
    adj = (vh * Wc[:, None]).sum(axis=-2)
    shots, npxg = adj[..., 0], adj[..., 1]
    adj[..., 2] = np.where(shots > 0, npxg / np.where(shots > 0, shots, 1), np.nan)
    return adj


def main() -> int:
    gs.config()
    ec = event_cells()
    log("player events")
    PE = player_events(ec)
    log("player minutes")
    PM, pm = player_minutes()
    names = pm.drop_duplicates("player_id").set_index("player_id").player_name
    tnames = gt.team_names()
    key = ["match_id", "player_id", "team_id", "cix"]
    X = PM.merge(PE, on=key, how="left").fillna({c: 0.0 for c in COUNTS})
    lost = PE.merge(PM[key], on=key, how="left", indicator=True)
    unmatched = int((lost._merge == "left_only").sum())
    X.to_parquet(OUT / "player_game_state_cells.parquet", index=False)
    cols = ["minutes"] + COUNTS
    tcells = pd.read_parquet(gs.OUT / "team_match_cells.parquet", columns=["season", "state3", "bucket", "minutes"])
    tdev = tcells[tcells.season.isin(["2024-25", "2025-26"])]
    w = tdev.groupby(["state3", "bucket"]).minutes.sum()
    Wc = np.array([w.get((s, b), 0.0) for s in STATES3 for b in range(6)])
    Wc = Wc / Wc.sum()
    league = np.zeros((18, len(cols)))
    lg = X.groupby("cix")[cols].sum()
    league[lg.index.values] = lg.values
    units = X.groupby(["season", "player_id", "team_id"]).minutes.sum()
    units = units[units >= MIN_MINUTES]
    rng = np.random.default_rng(gt.SEED)
    rows = []
    Xu = X.set_index(["season", "player_id", "team_id"]).sort_index()
    for (season, pid, tid), mins in units.items():
        d = Xu.loc[(season, pid, tid)]
        mids = np.sort(d.match_id.unique())
        mi = np.searchsorted(mids, d.match_id.values)
        A = np.zeros((len(mids), 18, len(cols)))
        np.add.at(A, (mi, d.cix.values), d[cols].values)
        P = A.sum(axis=0)
        raw = values(P.sum(axis=0))
        adj = adjusted(P, Wc, league)
        S = P.reshape(3, 6, -1).sum(axis=1)
        vs = values(S)
        draws = rng.integers(0, len(mids), (B, len(mids)))
        cnt = np.stack([np.bincount(r, minlength=len(mids)) for r in draws])
        Pb = np.einsum("bm,mck->bck", cnt, A)
        rb, ab = values(Pb.sum(axis=1)), adjusted(Pb, Wc, league)
        r = {"season": season, "player_id": int(pid), "team_id": int(tid), "player_name": names.get(pid), "team": tnames.get(tid),
             "minutes": float(mins), "matches": int(len(mids))}
        for i, s in enumerate(STATES3):
            r[f"minutes_{s}"] = float(S[i, 0])
            r[f"share_{s}"] = float(S[i, 0] / mins)
        for j, m in enumerate(METRICS):
            r[f"{m}_raw"], r[f"{m}_adj"] = raw[j], adj[j]
            r[f"{m}_raw_lo90"], r[f"{m}_raw_hi90"] = np.nanpercentile(rb[:, j], [5, 95])
            r[f"{m}_adj_lo90"], r[f"{m}_adj_hi90"] = np.nanpercentile(ab[:, j], [5, 95])
            d_ = ab[:, j] - rb[:, j]
            r[f"{m}_shift"] = adj[j] - raw[j]
            r[f"{m}_shift_lo90"], r[f"{m}_shift_hi90"] = np.nanpercentile(d_, [5, 95])
            for i, s in enumerate(STATES3):
                r[f"{m}_{s}"] = vs[i, j]
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_parquet(OUT / "player_game_state.parquet", index=False)
    info = {"units_900": int(len(out)), "bootstrap": B, "player_event_rows_without_minutes": unmatched, "labels": LABELS,
            "status": "exploratory; Analyst view only"}
    (OUT / "player_game_state_summary.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
