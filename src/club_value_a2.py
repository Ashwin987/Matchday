"""Club-specific transfer value, POST-HOC amendment 2 (config/club_value_amendment2.json). Writes data/club_value/amendment2/ only; the
registered (data/club_value/registered_run/) and amendment-1 (data/club_value/*) outputs are never touched.

    python src/club_value_a2.py value     primary-group depth charts, rotation taking, formation gaps, current club; mover check (post-hoc)
    python src/club_value_a2.py export    archive app/data/club_value/ (with hashes) -> app/data_archive/pre_club_value_a2/<UTC>/;
                                          copies the amendment-2 files to app/data/club_value/amendment2/ (+ meta.json with sha256)
    python src/club_value_a2.py all       value, export

Players by player_id. The per-90 forecast, points per goal and the minutes model are read unchanged.
"""
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import club_value as cv  # noqa: E402

ROOT = cv.ROOT
OUT = cv.OUT / "amendment2"
APP_OUT = cv.APP_OUT / "amendment2"
A2 = ROOT / "config" / "club_value_amendment2.json"
FULL = 900.0
GAP_TEXT = "{club} don't currently play with {article} {noun}; he'd need a new role. We only model his usual position."
NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder", "W": "winger",
        "ST": "striker"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def amendment2() -> dict:
    d = json.loads(A2.read_text(encoding="utf-8"))
    assert hashlib.sha256(cv.canon(d["amendment"]) if hasattr(cv, "canon") else
                          json.dumps(d["amendment"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest() \
        == d["settings_sha256"], "amendment 2 hash mismatch"
    return d


def a2_sha() -> str:
    return amendment2()["settings_sha256"]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ primary group (10.1)
def primary_groups(U: pd.DataFrame, upto: str | None = None) -> pd.Series:
    """group of his most-minutes row in his latest season with >= 900 minutes; else his latest season with minutes."""
    d = U if upto is None else U[U.season <= upto]
    tot = d.groupby(["player_id", "season"]).minutes.sum().rename("season_minutes").reset_index()
    full = tot[tot.season_minutes >= FULL].groupby("player_id").season.max()
    last = tot.groupby("player_id").season.max()
    pick = last.copy()
    pick.loc[full.index] = full
    x = d.merge(pick.rename("pick").reset_index(), on="player_id")
    x = x[x.season == x["pick"]].sort_values("minutes").groupby("player_id").tail(1)
    return x.set_index("player_id").group


def take2(v_him, s_model, inc_v, inc_s):
    """amendment 2 taking rule, vectorised over draws: outranked players first (lowest-ranked first); the rest proportionally from the
    players ranked above him (rotation). Returns his share (D,), upgrade sum (v_him - v_i) x share taken (D,), taken shares (D, n)."""
    v_him = np.atleast_1d(np.asarray(v_him, float))
    s_model = np.clip(np.atleast_1d(np.asarray(s_model, float)), 0, 1)
    if len(s_model) == 1 and len(v_him) > 1:
        s_model = np.repeat(s_model, len(v_him))
    if len(v_him) == 1 and len(s_model) > 1:
        v_him = np.repeat(v_him, len(s_model))
    n = len(inc_v)
    if n == 0:
        z = np.zeros(len(v_him))
        return z, z, np.zeros((len(v_him), 0))
    v, s = np.asarray(inc_v, float), np.asarray(inc_s, float)
    o = np.argsort(v, kind="stable")
    vo, so = v[o], s[o]
    below = vo[None, :] < v_him[:, None]
    avail = np.where(below, so[None, :], 0.0)
    cum_before = np.cumsum(avail, axis=1) - avail
    t_below = np.clip(np.minimum(avail, s_model[:, None] - cum_before), 0, None)
    rest = np.clip(s_model - t_below.sum(1), 0, None)
    above_s = np.where(~below, so[None, :], 0.0)
    tot_above = above_s.sum(1)
    frac = np.divide(rest, tot_above, out=np.zeros_like(rest), where=tot_above > 0)
    t_above = above_s * np.minimum(frac, 1.0)[:, None]
    t = t_below + t_above
    up = ((v_him[:, None] - vo[None, :]) * t).sum(1)
    T = np.zeros_like(t)
    T[:, o] = t
    return t.sum(1), up, T


class Context2(cv.Context):
    def __init__(self):
        super().__init__()
        self.A2 = amendment2()
        self.primary = primary_groups(self.U)

    def his(self, pid: int) -> dict:
        h = super().his(pid)
        h["row_group"] = h["group"]
        h["group"] = str(self.primary.get(pid, h["group"]))
        return h

    def squad_rows(self, team_id: int) -> tuple[pd.DataFrame, str]:
        seasons = sorted(self.X[self.X.team_id == team_id].season.unique())
        s = cv.SQUAD_SEASON if cv.SQUAD_SEASON in seasons else seasons[-1]
        r = self.X[(self.X.season == s) & (self.X.team_id == team_id)].copy()
        r["primary"] = [str(self.primary.get(int(p), g)) for p, g in zip(r.player_id, r.group)]
        return r, s

    def squad(self, team_id: int, group: str, exclude: int):
        r, s = self.squad_rows(team_id)
        sq = r[(r.primary == group) & (r.player_id != exclude)].copy()
        cs = self.CS[(self.CS.season == s) & (self.CS.team_id == team_id) & (self.CS.group == group)]
        slots = float(cs.slots.iloc[0]) if len(cs) else 0.0
        tot = sq.minutes.sum()
        sq["share_x"] = sq.minutes / tot if tot > 0 else 0.0
        sq["v"] = [self.inc_value(int(p), group) for p in sq.player_id]
        return sq, slots, s

    def actual_minutes(self, pid: int, team_id: int) -> dict:
        r = self.U[(self.U.player_id == pid) & (self.U.team_id == team_id)]
        cur = float(r[r.season == cv.SQUAD_SEASON].minutes.sum())
        full = r[(r.season != cv.SQUAD_SEASON)].groupby("season").minutes.sum()
        full = full[full >= FULL]
        return {"minutes_2026_27_so_far": cur, "full_season": None if full.empty else str(full.index.max()),
                "minutes_full_season": None if full.empty else float(full.iloc[-1])}

    def evaluate(self, pid: int, team_id: int, draws: int = 200, seed: int = 20604) -> dict:
        h = self.his(pid)
        g = h["group"]
        sq, slots, s = self.squad(team_id, g, pid)
        team = self.ppg.loc[team_id, "team"]
        current = h["current_team_id"] == team_id
        base = {"player_id": int(pid), "team_id": int(team_id), "team": team, "group": g, "row_group": h["row_group"], "squad_season": s,
                "is_current": current, "slots": slots, "forecast_p90": h["v"], "ppg": float(self.ppg.loc[team_id, "ppg"]),
                "amendment": "post-hoc amendment 2"}
        if current:
            am = self.actual_minutes(pid, team_id)
            return {**base, **am, "formation_gap": False, "label": "current club", "club_points": 0.0, "club_points_lo90": 0.0,
                    "club_points_hi90": 0.0, "minutes": am["minutes_full_season"] if am["minutes_full_season"] is not None else am["minutes_2026_27_so_far"],
                    "minutes_lo90": None, "minutes_hi90": None, "takes": [], "depth": self._depth(sq, slots), "n_group": int(len(sq)) + 1,
                    "rank": int(cv.rank_of(h["v"], sq.v.to_numpy())[0]), "outranks": int((sq.v < h["v"]).sum()), "upgrade_goals": 0.0,
                    "available_minutes": slots * 38 * self.L, "model_share": None, "from_above_minutes": 0.0}
        if len(sq) == 0 or slots <= 0:
            return {**base, "formation_gap": True, "label": "formation gap", "gap_text": GAP_TEXT.format(club=team, article="an" if NOUN[g][0] in "aeiou" else "a", noun=NOUN[g]),
                    "club_points": None, "club_points_lo90": None, "club_points_hi90": None, "minutes": None, "minutes_lo90": None, "minutes_hi90": None,
                    "takes": [], "depth": [], "n_group": 0, "rank": None, "outranks": 0, "upgrade_goals": None, "available_minutes": 0.0,
                    "model_share": None, "from_above_minutes": None}
        avail = slots * 38 * self.L
        inc_v, inc_s = sq.v.to_numpy(), sq.share_x.to_numpy()
        cap = min(1.0, 1 / slots)
        s_hat = float(np.minimum(self.predict(self.features(h, h["v"], inc_v, slots, len(sq), team_id), slots)[0], cap))
        lo_s, hi_s = float(np.clip(s_hat + self.q[0], 0, cap)), float(np.clip(s_hat + self.q[1], 0, cap))
        sh, up, Tk = take2(h["v"], s_hat, inc_v, inc_s)
        shl, _, _ = take2(h["v"], lo_s, inc_v, inc_s)
        shh, _, _ = take2(h["v"], hi_s, inc_v, inc_s)
        minutes = float(sh[0] * avail)
        goals = float(up[0] * avail / 90 * self.B["k"])
        f0 = float(self.ppg.loc[team_id, "f_shrunk"])
        res = {**base, "formation_gap": False, "available_minutes": avail, "one_slot_minutes": 38 * self.L, "model_share": s_hat,
               "minutes": minutes, "minutes_lo90": float(shl[0] * avail), "minutes_hi90": float(shh[0] * avail), "label": cv.label(minutes, self.R),
               "upgrade_goals": goals, "club_points": goals * self.B["b"] * f0, "outranks": int((inc_v < h["v"]).sum()), "n_group": int(len(sq)) + 1,
               "rank": int(cv.rank_of(h["v"], inc_v)[0]),
               "from_above_minutes": float(Tk[0][inc_v >= h["v"]].sum() * avail),
               "takes": sorted([{"player_id": int(p), "name": n, "minutes": float(t * avail), "value_p90": float(v), "ranked_above": bool(v >= h["v"])}
                                for p, n, t, v in zip(sq.player_id, sq.player_name, Tk[0], inc_v) if t > 1e-9], key=lambda t: -t["minutes"]),
               "depth": self._depth(sq, slots)}
        if draws:
            rng = np.random.default_rng([seed, int(pid), int(team_id)])
            vd = h["v"] + h["sd"] * rng.standard_normal(draws)
            sd_ = self.predict(self.features(h, vd, inc_v, slots, len(sq), team_id), slots) + rng.choice(self.resid, draws)
            sd_ = np.clip(sd_, 0, cap)
            kd = self.B["k"] + self.B["se_k"] * rng.standard_normal(draws)
            bd = self.B["b"] + self.B["se_b"] * rng.standard_normal(draws)
            fd = self.fdraw[int(team_id)][np.arange(draws) % 200]
            _, upd, _ = take2(vd, sd_, inc_v, inc_s)
            pd_ = upd * avail / 90 * kd * bd * fd
            res["club_points_lo90"], res["club_points_hi90"] = float(np.percentile(pd_, 5)), float(np.percentile(pd_, 95))
        return res

    def _depth(self, sq, slots):
        avail = slots * 38 * self.L
        return [{"player_id": int(p), "name": n, "value_p90": float(v), "minutes": float(s_ * avail)}
                for p, n, v, s_ in sorted(zip(sq.player_id, sq.player_name, sq.v, sq.share_x), key=lambda z: -z[2])]


# ------------------------------------------------------------------------------------------------ 10.1 removals
def removals(C: Context2) -> pd.DataFrame:
    rows = []
    for tid in C.clubs.team_id:
        r, s = C.squad_rows(int(tid))
        for x in r[r.group != r.primary].itertuples():
            lit = str(x.group)  # literal rule: latest-season most-minutes row
            rows.append({"team_id": int(tid), "team": x.team, "squad_season": s, "player_id": int(x.player_id), "player_name": x.player_name,
                         "removed_from": x.group, "placed_in": x.primary, "minutes_in_squad_season": float(x.minutes),
                         "removed_by_literal_latest_season_rule": lit != str(C.latest.group.get(int(x.player_id), lit))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ mover check (post-hoc)
def mover_check2(C: Context2) -> tuple[pd.DataFrame, dict]:
    X, CS, A, model = C.X, C.CS, cv.ages(), C.model
    M = pd.read_csv(ROOT / "data" / "system_fit" / "movers" / "movers.csv")
    M = M[M.evaluated].reset_index(drop=True)
    prev = pd.read_csv(cv.OUT / "mover_minutes_check.csv")
    rows = []
    for m in M.itertuples():
        sb, sa = m.season_before, m.season_after
        prim = primary_groups(C.U, upto=sb)
        me = X[(X.season == sb) & (X.player_id == m.player_id)].sort_values("minutes")
        old = me[me.team_id == m.old_team_id]
        old = old.iloc[-1] if len(old) else me.iloc[-1]
        g = str(prim.get(m.player_id, me.iloc[-1].group))
        sq_season = sb if ((X.season == sb) & (X.team_id == m.new_team_id)).any() else sa
        pr_sq = primary_groups(C.U, upto=sq_season)
        rr = X[(X.season == sq_season) & (X.team_id == m.new_team_id) & (X.player_id != m.player_id)].copy()
        rr["primary"] = [str(pr_sq.get(int(p), gg)) for p, gg in zip(rr.player_id, rr.group)]
        sq = rr[rr.primary == g]
        vb = X[X.season == sb].groupby("player_id").apply(lambda d: (d.rating_value.sum() + 10 * d.gmean.iloc[0]) / (d.minutes.sum() + 900) * 90,
                                                          include_groups=False)
        gm = float(X[(X.season == sb) & (X.group == g)].gmean.iloc[0])
        inc_v = np.array([vb.get(p, gm) for p in sq.player_id])
        tot = sq.minutes.sum()
        inc_s = (sq.minutes / tot).to_numpy() if tot > 0 else np.zeros(len(sq))
        v_him = float(vb[m.player_id])
        cs = CS[(CS.season == sq_season) & (CS.team_id == m.new_team_id) & (CS.group == g)]
        gap = len(sq) == 0 or len(cs) == 0
        slots = float(cs.slots.iloc[0]) if len(cs) else float(C.league_slots[g])
        age = A[(A.season == sb) & (A.player_id == m.player_id)].age
        pt = float(old.minutes / (old.matches * old.L_cs))
        f = pd.DataFrame([{"rank": cv.rank_of(v_him, inc_v)[0], "slots": slots, "n_group": len(sq) + 1,
                           "age": float(age.iloc[0]) if len(age) else np.nan, "prior_share": pt / slots if slots > 0 else float(old.share)}])
        cap = min(1.0, 1 / slots) if slots > 0 else 1.0
        s_raw = float(min(float(model.predict(f)[0]), cap))
        s_pred = s_raw if gap else float(take2(v_him, s_raw, inc_v, inc_s)[0][0])
        act = X[(X.season == sa) & (X.player_id == m.player_id) & (X.team_id == m.new_team_id)]
        capr = CS[(CS.season == sa) & (CS.team_id == m.new_team_id) & (CS.group == g)]
        actual = float(min(1.0, act.minutes.sum() / capr.group_minutes.iloc[0])) if len(capr) and len(act) else 0.0
        rows.append({"window": m.window, "player_id": int(m.player_id), "player_name": m.player_name, "old_team": m.old_team, "new_team": m.new_team,
                     "group": g, "squad_season": sq_season, "destination_gap": gap, "n_group": len(sq) + 1, "prior_share": float(old.share),
                     "prior_playing_time": pt, "slots_destination": slots, "model_share": s_raw, "predicted_share": s_pred, "actual_share": actual})
    D = pd.DataFrame(rows)
    D = D.merge(prev[["player_id", "window", "predicted_share", "predicted_share_registered", "actual_share"]].rename(
        columns={"predicted_share": "predicted_share_a1", "actual_share": "actual_share_a1"}), on=["player_id", "window"], how="left")
    rng = np.random.default_rng(20602)
    idx = rng.integers(0, len(D), size=(2000, len(D)))
    eb = np.abs(D.actual_share - D.prior_share).to_numpy()
    out = {"label": "post-hoc amendment, previously used sample", "n": len(D), "mae_baseline_same_share": float(eb.mean())}
    for k, col in [("amendment2", "predicted_share"), ("amendment1", "predicted_share_a1"), ("registered", "predicted_share_registered"),
                   ("model_raw_a2", "model_share")]:
        e = np.abs(D.actual_share - D[col]).to_numpy()
        dd = e[idx].mean(1) - eb[idx].mean(1)
        out[k] = {"mae": float(e.mean()), "difference_vs_same_share": float(e.mean() - eb.mean()),
                  "difference_ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
    out["zero_predicted_a2"] = int((D.predicted_share <= 1e-9).sum())
    out["destination_gap"] = int(D.destination_gap.sum())
    out["group_changed_vs_a1"] = int((D.group != prev.set_index(["player_id", "window"]).loc[list(zip(D.player_id, D.window))].group.values).sum())
    out["by_window"] = {w: {"n": len(d), "mae_a2": float(np.abs(d.actual_share - d.predicted_share).mean()),
                            "mae_same_share": float(np.abs(d.actual_share - d.prior_share).mean())} for w, d in D.groupby("window")}
    return D, out


def stage_value():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = Context2()
    RM = removals(C)
    RM.to_csv(OUT / "depth_chart_removals.csv", index=False, encoding="utf-8")
    MC, mres = mover_check2(C)
    MC.to_csv(OUT / "mover_minutes_check.csv", index=False, encoding="utf-8")
    log(f"mover check a2: {json.dumps(mres)[:600]}")
    rows = []
    for i, pid in enumerate(C.pool.player_id):
        for tid in C.clubs.team_id:
            rows.append(C.evaluate(int(pid), int(tid)))
        if (i + 1) % 50 == 0:
            log(f"value {i + 1}/{len(C.pool)} players")
    D = pd.DataFrame(rows)
    D["takes"] = D.takes.map(lambda x: json.dumps(x, ensure_ascii=False))
    D["depth"] = D.depth.map(lambda x: json.dumps(x, ensure_ascii=False))
    D.to_parquet(OUT / "club_value.parquet", index=False)
    pg = pd.DataFrame({"player_id": C.pool.player_id, "group": [str(C.primary.get(int(p))) for p in C.pool.player_id],
                       "row_group": [str(C.latest.group.get(int(p))) for p in C.pool.player_id]})
    pg.to_csv(OUT / "slotted_groups.csv", index=False)
    gaps = D[D.formation_gap].groupby("team").group.unique().map(list).to_dict()
    nz = D[~D.is_current & ~D.formation_gap]
    (OUT / "value.json").write_text(json.dumps({
        "label": "post-hoc amendment 2", "amendment2_sha256": a2_sha(), "settings_sha256": cv.sha(), "amendment1_sha256": cv.amendment_sha(),
        "rows": len(D), "players": int(D.player_id.nunique()), "clubs": int(D.team_id.nunique()), "runtime_s": time.time() - t0,
        "labels": D.label.value_counts().to_dict(), "formation_gap_rows": int(D.formation_gap.sum()), "formation_gaps_by_club": gaps,
        "zero_minutes_non_gap": int((nz.minutes <= 1e-9).sum()), "removals": len(RM),
        "primary_differs_from_row_group": int((pg.group != pg.row_group).sum()), "mover_check": mres}, indent=1, default=str), encoding="utf-8")
    log(f"value a2: {len(D)} rows, {int(D.formation_gap.sum())} gap rows, {len(RM)} removals in {time.time() - t0:.0f}s")


def stage_export():
    files = ["club_value.parquet", "value.json", "mover_minutes_check.csv", "depth_chart_removals.csv", "slotted_groups.csv"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    arc = ROOT / "app" / "data_archive" / "pre_club_value_a2" / stamp
    arc.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for p in sorted(cv.APP_OUT.rglob("*")):
        if p.is_file():
            rel = p.relative_to(cv.APP_OUT)
            (arc / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, arc / rel)
            hashes[rel.as_posix()] = sha_file(p)
            assert sha_file(arc / rel) == hashes[rel.as_posix()]
    (arc / "hashes.json").write_text(json.dumps(hashes, indent=1), encoding="utf-8")
    APP_OUT.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(OUT / f, APP_OUT / f)
        assert sha_file(OUT / f) == sha_file(APP_OUT / f)
    (APP_OUT / "meta.json").write_text(json.dumps({"label": "post-hoc amendment 2", "amendment2_sha256": a2_sha(),
                                                    "files_sha256": {f: sha_file(APP_OUT / f) for f in files}, "archive": arc.relative_to(ROOT).as_posix()},
                                                   indent=1), encoding="utf-8")
    log(f"archived {len(hashes)} files to {arc}; exported {len(files)} files to {APP_OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "all":
        stage_value()
        stage_export()
    else:
        {"value": stage_value, "export": stage_export}.get(cmd, lambda: print(__doc__))()
