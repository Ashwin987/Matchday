"""Scouting cards: the data behind each card (DESCRIPTIVE and EXPLORATORY). Rendering is src/viz/scouting_card.py.

    python src/scouting_data.py ages       ages from the saved match pages (allowed 2025-26 + 2026-27 r1-10 matches only)
    python src/scouting_data.py m0         the M0 rating-value model refitted on current data (2025-26 + 2026-27 r1-10)
    python src/scouting_data.py cards      card data (JSON) for the named players + the 10 x 20 club table
    python src/scouting_data.py settings   settings.json and output hashes

Current data only: 2025-26 and 2026-27 rounds 1-10. No post-move outcome is computed for any mover: nothing here
reads a mover file, a mover residual or a post-move target, and every 2026-27 row of a CURRENT MOVER (a player whose
2026-27 team differs from his 2025-26 team) is left out of the M0 fit, the role templates and the usage comparisons, so
a mover's post-move matches never feed his own (or anyone's) card.
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import roles as rl  # noqa: E402

OUT = ROOT / "data" / "scouting"
CARDS = OUT / "cards"
CUR = ["2025-26", "2026-27"]
PLAYERS = ["Bruno Fernandes", "Florian Wirtz", "Bukayo Saka", "Cole Palmer", "Declan Rice", "Rayan Cherki",
           "Morgan Gibbs-White", "Elliot Anderson", "Mohammed Kudus", "Antoine Semenyo"]
LABEL = "descriptive and exploratory (scouting card)"
Y = "y1_rating_p90"
Z90 = 1.6448536269514722
MIN_TEMPLATE_PLAYERS = 2
DISP_BAND = 0.02                     # |displacement| below 2 percentage points of team on-ball actions = "share the ball"
EXPECTED_ROLES = {"DC": {1, 2}, "DR": {3}, "DMR": {3, 7}, "DL": {5}, "DML": {5, 6}, "DMC": {4}, "MC": {4}, "ML": {6},
                  "MR": {7}, "AMC": {4}, "AML": {6}, "AMR": {7}, "FW": {6, 7, 8}, "FWL": {6, 8}, "FWR": {7, 8}}
RISK = [("unusualness", "Unusualness (exploratory): mean mismatch to all 20 clubs' role templates"),
        ("turnovers_p90", "Turnovers per 90"), ("counters_conceded_p90", "Counters conceded per 90 (after his turnovers)"),
        ("usage", "Usage: share of team on-ball actions while on the pitch"),
        ("value_per100_actions", "Value per 100 on-ball actions (efficiency)"),
        ("gains_p90", "Gains per 90 (positive action value)"), ("losses_p90", "Losses per 90 (negative action value, size)")]
RISK_FLAGS = ["unusualness", "turnovers_p90", "counters_conceded_p90", "losses_p90"]     # higher percentile = more risk


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def slug(name: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


# ------------------------------------------------------------------------------------------------ squads
def counts() -> pd.DataFrame:
    c = rl.load_counts()
    c = c[c.season.isin(CUR)]
    assert set(c[c.season == "2026-27"].match_id) <= set(rl.allowed_matches().match_id)
    return c


def squads(c: pd.DataFrame) -> pd.DataFrame:
    """Each player's team with most minutes in 2025-26 and in 2026-27 (rounds 1-10); current mover flag."""
    m = c.groupby(["season", "player_id", "team_id"]).minutes.sum().reset_index().sort_values("minutes")
    top = m.groupby(["season", "player_id"]).last().reset_index()
    s = top.pivot(index="player_id", columns="season", values="team_id")
    s.columns = [f"team_{c}" for c in s.columns]
    s["current_mover"] = s["team_2025-26"].notna() & s["team_2026-27"].notna() & (s["team_2025-26"] != s["team_2026-27"])
    return s


def pool_units(P, sq) -> pd.DataFrame:
    """roles-v1 units (>= 900 minutes) of 2025-26 and 2026-27 r1-10, without 2026-27 units of current movers."""
    U = P.units[P.units.season.isin(CUR)].copy()
    movers = set(sq.index[sq.current_mover])
    U = U[~((U.season == "2026-27") & U.player_id.isin(movers))]
    return U.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ ages
def stage_ages():
    """Integer age (years) from WhoScored's matchCentreData player entries on saved pages; latest allowed match."""
    import extract
    from concurrent.futures import ThreadPoolExecutor
    a = rl.allowed_matches()
    a = a[a.season.isin(CUR)]

    def read(mid):
        p = extract.find_page(int(mid))
        text = extract.read_text(p)
        d, _ = json.JSONDecoder().raw_decode(text, text.find("{", text.find(extract.KEY)))
        return [(int(mid), int(pl["playerId"]), pl.get("age"), pl.get("name")) for side in ("home", "away")
                for pl in d[side]["players"]]

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(read, a.match_id) for r in rs]
    df = pd.DataFrame(rows, columns=["match_id", "player_id", "age", "page_name"]).merge(a, on="match_id")
    df = df[df.age.notna()].sort_values(["date", "match_id"])
    last = df.groupby("player_id").last().reset_index()
    last["source"] = "WhoScored matchCentreData 'age' on the saved page of the player's latest allowed match"
    OUT.mkdir(parents=True, exist_ok=True)
    last.to_parquet(OUT / "player_ages.parquet", index=False)
    log(f"ages: {len(last)} players from {a.shape[0]} pages (latest allowed match {df.date.max()})")


# ------------------------------------------------------------------------------------------------ M0
def stage_m0():
    import system_fit_model as sm
    sq = squads(counts())
    U = sm.load_units()
    U = U[U.season.isin(CUR)]
    movers = set(sq.index[sq.current_mover])
    U = U[~((U.season == "2026-27") & U.player_id.isin(movers))].reset_index(drop=True)
    des = sm.Design(U, sm.added_features())
    r = sm.fit_mixed(U, Y, "M0", des, U.minutes.mean())
    r["design"], r["fit_seasons"], r["wmean"] = des, CUR, float(U.minutes.mean())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m0_y1_current.pkl").write_bytes(pickle.dumps(r))
    log(f"M0 on current data: n {r['n']} converged {r['converged']} tau2 {float(r['cov_re'][0, 0]):.5f} "
        f"sigma2 {r['scale']:.5f} ({r['seconds']}s)")


def m0_forecasts(pool: pd.DataFrame) -> pd.DataFrame:
    """Forecast of rating value per 90 for each pool player (his latest unit's role and depth, home 0.5, opponent
    style and strength 0, game-state shares at his current-data means, plus his random effect), with a 90% interval
    from the fixed-effect covariance and the random effect's conditional variance."""
    import system_fit_model as sm
    r = sm.load_fit(OUT / "m0_y1_current.pkl")
    des = r["design"]
    U = sm.load_units()
    sq = squads(counts())
    movers = set(sq.index[sq.current_mover])
    U = U[U.season.isin(CUR) & ~((U.season == "2026-27") & U.player_id.isin(movers))]
    smb = pd.read_parquet(ROOT / "data" / "roles" / "season_memberships.parquet")
    dev_u = smb[smb.season.isin(["2024-25", "2025-26"])]
    mu_x, sd_x = dev_u.onball_mean_x.mean(), dev_u.onball_mean_x.std()
    tau2, s2 = float(r["cov_re"][0, 0]), float(r["scale"])
    rows, cv = [], []
    for u in pool.itertuples(index=False):
        mine = U[U.player_id == u.player_id]
        w = mine.minutes.values
        gs = {g: float(np.average(mine[g].values, weights=w)) if len(mine) else 0.0 for g in sm.GS}
        rows.append({"player_id": u.player_id, "role": int(u.role), "depth": float((u.onball_mean_x - mu_x) / sd_x),
                     "home": 0.5, **{c: 0.0 for c in sm.OPP}, **gs, "opp_strength": 0.0,
                     **{o: float(des.mean[o]) for o in sm.OWN}})          # not in M0; required by the design only
        sw = (mine[Y].notna() * mine.minutes / r["wmean"]).sum()
        cv.append(1.0 / (1.0 / tau2 + sw / s2) if tau2 > 0 else 0.0)
    X = pd.DataFrame(rows)
    p = sm.predict(r, X, des)
    M, names, _ = des.matrix(X, "M0")
    fe_var = np.einsum("ij,jk,ik->i", M, r["fe_cov"].loc[names, names].values, M)
    se = np.sqrt(fe_var + np.array(cv))
    return pd.DataFrame({"player_id": pool.player_id.values, "m0_forecast": p, "m0_lo90": p - Z90 * se, "m0_hi90": p + Z90 * se})


# ------------------------------------------------------------------------------------------------ cards
class Templates:
    def __init__(self, P, pool):
        self.P, self.pool = P, pool.reset_index(drop=True)
        self.Z = P.zmat(list(zip(pool.season, pool.player_id, pool.team_id)))
        self.w = pool.m30.to_numpy(float)

    def _avg(self, mask):
        return np.average(self.Z[mask], axis=0, weights=self.w[mask])

    def team(self, team_id, role, pid):
        b = self.pool
        m = ((b.team_id == team_id) & (b.role == role) & (b.player_id != pid)).to_numpy()
        n = int(b[m].player_id.nunique())
        if n < MIN_TEMPLATE_PLAYERS:
            return self.league(role, pid), "league role mean", n
        return self._avg(m), "team", n

    def league(self, role, pid):
        b = self.pool
        return self._avg(((b.role == role) & (b.player_id != pid)).to_numpy())


def latest_units(pool):
    return pool.sort_values(["season", "m30"]).groupby("player_id").last().reset_index()


class Context:
    """Everything a card needs, built once (current data; current movers' 2026-27 rows excluded)."""

    def __init__(self):
        import system_fit_v3 as v3
        self.v3 = v3
        self.P = P = v3.Profiles()
        self.c = c = counts()
        self.sq = sq = squads(c)
        self.pool = pool = pool_units(P, sq)
        self.lat = lat = latest_units(pool)
        self.T = Templates(P, pool)
        self.teams = v3.current_teams(P)
        assert len(self.teams) == 20
        self.tname = c.groupby("team_id").team.last()
        self.names = json.loads((ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
        self.w_league = json.loads((ROOT / "data" / "system_fit_v3_robust" / "h_a_control_placebo.json").read_text(
            encoding="utf-8"))["w_i_league_blend"]["all"]
        risk = pd.read_parquet(ROOT / "data" / "system_fit" / "risk" / "risk_profile.parquet")
        risk = lat[["season", "player_id", "team_id"]].merge(risk, on=["season", "player_id", "team_id"], how="left")
        risk["losses_p90"] = -risk["losses_p90"]             # stored negative; the card shows the size (higher = more lost)
        self.ages = pd.read_parquet(OUT / "player_ages.parquet").set_index("player_id")
        self.fc = m0_forecasts(lat).set_index("player_id")
        # unusualness for every pool player (peers need it): mean mismatch to the 20 current clubs' role templates
        self.Zl = {int(u.player_id): P.z(u.season, u.player_id, u.team_id) for u in lat.itertuples(index=False)}
        self._tc = {}
        unus = {pid: float(np.mean([v3.dist(self.Zl[pid], self.tmpl(t, r, pid)[0]) for t in self.teams.team_id]))
                for pid, r in zip(lat.player_id, lat.role)}
        risk["unusualness"] = risk.player_id.map(unus)
        self.risk = risk
        self.cur_team = sq["team_2026-27"]
        # current squads: a player belongs to the club he played most for in 2026-27 r1-10
        lat["current_team_id"] = lat.player_id.map(self.cur_team)
        self.usage = risk.set_index("player_id").usage

    def tmpl(self, team, role, pid):
        k = (int(team), int(role), int(pid))
        if k not in self._tc:
            self._tc[k] = self.T.team(*k)
        return self._tc[k]

    def player_ids(self) -> list:
        return [int(p) for p in self.lat.player_id]


def card_data(ctx: "Context", pid: int, name: str | None = None, templates: bool = False) -> dict:
    """The card for one player, by player_id. templates=True adds each club's role-template zone shares (raw) and the
    top ball-user's player_id."""
    v3, P, lat, c = ctx.v3, ctx.P, ctx.lat, ctx.c
    u = lat[lat.player_id == pid].iloc[0]
    name = name or u.player_name
    pid, role = int(u.player_id), int(u.role)
    now = ctx.Zl[pid]
    cur_team = ctx.cur_team
    cur = int(cur_team.get(pid)) if pd.notna(cur_team.get(pid, np.nan)) else int(u.team_id)
    flag = bool(EXPECTED_ROLES.get(u.listed_position) is not None and role not in EXPECTED_ROLES[u.listed_position])
    peers = ctx.risk[ctx.risk.role == role]
    me = ctx.risk[ctx.risk.player_id == pid].iloc[0]
    rk = []
    for k, lab in RISK:
        v = peers[k].dropna()
        rk.append({"metric": k, "label": lab, "value": float(me[k]), "percentile": float(100 * (v < me[k]).mean() + 50 * (v == me[k]).mean()),
                   "n_peers": int(len(v)), "exploratory": k == "unusualness"})
    lg = ctx.T.league(role, pid)
    pred = ctx.w_league * now + (1 - ctx.w_league) * lg
    raw_now, raw_pred = P.unstd(now), P.unstd(pred)
    f = ctx.fc.loc[pid]
    strip = lat[lat.role == role][["player_id", "player_name"]].assign(forecast=lambda d: d.player_id.map(ctx.fc.m0_forecast))
    clubs = []
    my_use = float(ctx.usage.get(pid))
    for t in ctx.teams.itertuples(index=False):
        tv, src, n = ctx.tmpl(t.team_id, role, pid)
        mates = lat[(lat.current_team_id == t.team_id) & (lat.role == role) & (lat.player_id != pid)]
        mates = mates.assign(usage=mates.player_id.map(ctx.usage)).dropna(subset=["usage"]).sort_values("usage")
        top = None
        if len(mates):
            top = mates.iloc[-1]
            disp, who, who_use = my_use - float(top.usage), top.player_name, float(top.usage)
            short = who.split()[-1]
            if disp > DISP_BAND:
                note = f"would take over as the main ball-user in the role from {short}"
            elif disp >= -DISP_BAND:
                note = f"would share the ball with {short}"
            else:
                note = f"would compete with {short} for the ball ({short} uses more of it)"
        else:
            disp, who, who_use = np.nan, None, np.nan
            note = "no current player in his role with a 900-minute unit: he would likely be the main ball-user"
        if t.team_id == cur:
            note = "his current club: " + note.replace("would take over as the main ball-user in the role from",
                                                       "main ball-user ahead of").replace("would ", "")
        row = {"team": t.team, "team_id": int(t.team_id), "is_current": t.team_id == cur,
               "mismatch": float(v3.dist(now, tv)), "template_source": src, "template_players": n,
               "top_user": who, "top_user_usage": who_use, "displacement": disp, "note": note}
        if templates:
            row["top_user_id"] = None if top is None else int(top.player_id)
            row["template_zones"] = P.unstd(tv)[rl.ON].tolist()
        clubs.append(row)
    clubs = sorted(clubs, key=lambda d: (-d["displacement"] if not np.isnan(d["displacement"]) else -9))
    age = ctx.ages.age.get(pid)
    flags = sorted([d for d in rk if d["metric"] in RISK_FLAGS], key=lambda d: -d["percentile"])
    return {"label": LABEL, "name": name, "slug": slug(name), "player_id": pid,
            "team": ctx.tname.get(cur, u.team), "profile_unit": {"season": u.season, "team": u.team, "minutes": float(u.minutes)},
            "current_team_source": "most minutes in 2026-27 r1-10" if pd.notna(cur_team.get(pid, np.nan)) else "latest unit",
            "minutes_current_data": float(c[c.player_id == pid].minutes.sum()),
            "role": role, "role_name": ctx.names[str(role)], "listed_position": u.listed_position, "role_position_flag": flag,
            "age": None if age is None or pd.isna(age) else int(age),
            "age_source": "WhoScored page 'age' at his latest allowed match" if age is not None else None,
            "forecast": {"value": float(f.m0_forecast), "lo90": float(f.m0_lo90), "hi90": float(f.m0_hi90),
                         "units": "rating value per 90 (pv-v1.1), M0 refitted on 2025-26 + 2026-27 r1-10",
                         "strip": strip[["player_name", "forecast"]].to_dict("records")},
            "zones": {"now": raw_now[rl.ON].tolist(), "predicted": raw_pred[rl.ON].tolist(), "w_league": ctx.w_league,
                      "order": rl.ON, "nx": rl.NX, "ny": rl.NY, "y_names": rl.Y_NAMES},
            "risk": rk, "clubs": clubs, "risk_flags_top3": [d["metric"] for d in flags[:3]]}


def stage_cards():
    t0 = time.time()
    ctx = Context()
    CARDS.mkdir(parents=True, exist_ok=True)
    club_rows, done, skipped = [], [], []
    for name in PLAYERS:                       # the named list; everything after this is keyed on player_id
        hit = ctx.lat[ctx.lat.player_name == name]
        if hit.empty:
            skipped.append(name)
            continue
        card = card_data(ctx, int(hit.iloc[0].player_id), name)
        (CARDS / f"{card['slug']}.json").write_text(json.dumps(card, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        for cl in card["clubs"]:
            club_rows.append({"player": name, **{k: cl[k] for k in ("team", "is_current", "mismatch", "template_source",
                                                                     "displacement", "top_user", "note")}})
        done.append(name)
    pd.DataFrame(club_rows).to_csv(OUT / "club_tables.csv", index=False, encoding="utf-8")
    (OUT / "players.json").write_text(json.dumps({"label": LABEL, "cards": done, "skipped_no_900_unit": skipped},
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"cards {done}; skipped {skipped} ({time.time() - t0:.0f}s)")


def stage_settings():
    import pv_v11 as pv
    s = {"label": LABEL, "data": "2025-26 + 2026-27 rounds 1-10", "players": PLAYERS, "min_template_players": MIN_TEMPLATE_PLAYERS,
         "displacement_band": DISP_BAND, "current_movers_excluded_2026_27_rows": True,
         "expected_roles_by_listed_position": {k: sorted(v) for k, v in EXPECTED_ROLES.items()}}
    (OUT / "settings.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    skip = {"output_hashes.json", "prior_file_hashes.json"}
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in skip}
    for p in sorted((ROOT / "reports" / "visuals" / "scouting").glob("*")):
        rec[p.relative_to(ROOT).as_posix()] = pv.sha_file(p)
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    changed = [f for f, h in prior.items() if pv.sha_file(ROOT / f) != h]
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}; frozen changed: {changed}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"ages": stage_ages, "m0": stage_m0, "cards": stage_cards, "settings": stage_settings}.get(cmd, lambda: print(__doc__))()
