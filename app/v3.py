"""App v3 "Matchday" API: story beats and plain sentences generated from frozen outputs (read-only, GET only).

Every sentence comes with the Analyst numbers it was written from ("analyst"), so tests can check that the words follow the
numbers. Rules: config/app_v3.json. Words: app/content/plain_language_v3.json. Data: the existing app stores plus app/data/v3/
(app/build_data_v3.py). Registered on the main FastAPI app by server.py (register()).

Endpoints: /v3/meta, /v3/search, /v3/hub, /v3/sim-options, /v3/simulate, /v3/departure, /v3/player/{pid},
/v3/player/{pid}/details, /v3/club/{tid}, /v3/transfer, /v3/results.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException, Query

APP = Path(__file__).resolve().parent
ROOT = APP.parent
IMG = APP / "web" / "img" / "players"
MARKET_DIR = APP / "data" / "market"                             # Part 2: app/data/market/bargains.json (src/bargains.py); patchable in tests
GEMS = "Hidden gems (by performance)"
GEMS_NOTE = "Chosen on performance only. Price and contract are not considered yet."
PRICE_MISSING = "price not entered"


def relabel(t):
    """'Diamonds' -> 'Hidden gems' in app text (frozen content files are not edited; the label is applied when served)."""
    if not isinstance(t, str):
        return t
    for a, b in (("Diamonds", "Hidden gems"), ("diamonds", "hidden gems"), ("Diamond", "Hidden gem"), ("diamond", "hidden gem")):
        t = t.replace(a, b)
    return t
GROUP_NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder",
              "W": "winger", "ST": "striker"}
GROUP_PLURAL = {"GK": "goalkeepers", "CB": "centre-backs", "FB": "full-backs", "DM/CM": "central midfielders", "AM": "attacking midfielders",
                "W": "wingers", "ST": "strikers"}
srv = None                                                     # the server module (set by register)


def cfg() -> dict:
    return json.loads((ROOT / "config" / "app_v3.json").read_text(encoding="utf-8"))


def n1(x) -> str:
    """One decimal, never '-0.0'."""
    s = f"{float(x):.1f}"
    return "0.0" if s == "-0.0" else s


def n2(x) -> str:
    s = f"{float(x):.2f}"
    return "0.00" if s == "-0.00" else s


def likely(lo, hi, f=n1) -> str:
    return f"likely between {f(lo)} and {f(hi)}"


def fnum(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def photo_url(pid: int, root: Path = IMG):
    """A photo is shown only if app/web/img/players/<player_id>.(jpg|png|webp) exists (none are shipped; only licensed images may be
    added, see app/web/img/players/README.md); otherwise None -> initials on the club's kit colours."""
    for ext in (".jpg", ".png", ".webp"):
        if (root / f"{int(pid)}{ext}").exists():
            return f"/web/img/players/{int(pid)}{ext}"
    return None


def initials(name: str) -> str:
    parts = [w for w in str(name).replace("-", " ").split() if w and w[0].isalpha()]
    return ((parts[0][0] + parts[-1][0]) if len(parts) > 1 else str(name)[:2]).upper()


class V3:
    def __init__(self):
        d = APP / "data" / "v3"
        self.cfg = cfg()
        self.pool = pd.read_parquet(d / "diamonds_pool_2025_26.parquet")
        self.levels = pd.read_csv(d / "levels_v2.csv").set_index("group").replacement_v2_p90.to_dict()
        P = srv.store_par()
        self.kb = float(P.bk["B"]["k"] * P.bk["B"]["b"])
        lang = APP / "content" / "plain_language_v3.json"
        self.lang = json.loads(lang.read_text(encoding="utf-8"))
        for f in self.lang["findings"]:
            for k in ("title", "scout", "analyst"):
                f[k] = relabel(f.get(k))
        self.metrics = {m["key"]: m for m in self.lang["metrics"]}
        self.results = json.loads((APP / "content" / "results_v3.json").read_text(encoding="utf-8"))
        self.clubs = {c["team_id"]: c for c in json.loads((APP / "content" / "clubs.json").read_text(encoding="utf-8"))["clubs"]}
        self.scout = srv.store().scout
        self.sim_clubs = sorted({(c["team_id"], c["team"]) for c in next(iter(self.scout["cards"].values()))["clubs"]}, key=lambda x: x[1])
        cv = APP / "data" / "club_value"
        self.cv = None
        if (cv / "club_value.parquet").exists():                       # Part 1: club-specific transfer value (src/club_value.py export)
            T = pd.read_parquet(cv / "club_value.parquet")
            self.cv = T.set_index(["player_id", "team_id"]).sort_index()
            self.cv_minutes = json.loads((cv / "minutes.json").read_text(encoding="utf-8"))
            self.cv_ppg = json.loads((cv / "ppg.json").read_text(encoding="utf-8"))
            self.cv_ppg_club = {c["team_id"]: c for c in self.cv_ppg["clubs"]}
            self.cv_meta = json.loads((cv / "meta.json").read_text(encoding="utf-8"))
            self.cv_cfg = json.loads((ROOT / "config" / "club_value.json").read_text(encoding="utf-8"))["rules"]


@lru_cache(maxsize=1)
def v3() -> V3:
    return V3()


_market_cache = {}


def market_data():
    """app/data/market/bargains.json (written by src/bargains.py) or None while no market values are entered."""
    f = MARKET_DIR / "bargains.json"
    if not f.exists():
        return None
    key = (str(f), f.stat().st_mtime_ns)
    if key not in _market_cache:
        _market_cache.clear()
        _market_cache[key] = json.loads(f.read_text(encoding="utf-8"))
    return _market_cache[key]


def money(x: float) -> str:
    return f"£{x / 1e6:.1f}m"


def market(pid: int) -> dict:
    """Market value (source and date), contract and wage estimate for one player, or the 'price not entered' state."""
    M = market_data()
    e = (M or {}).get("players", {}).get(str(int(pid)))
    if not e or "market_value_gbp" not in e:
        out = {"status": "missing", "scout": PRICE_MISSING, "gems_note": GEMS_NOTE}
        if e:                                                     # contract or wage without a value
            out.update({k: e[k] for k in ("contract_expiry", "contract_months", "expiring", "annual_wage_gbp", "wage_source", "wage_label") if k in e})
        return out
    parts = [f"Market value {money(e['market_value_gbp'])} ({e['value_source']}, {e['value_date']})"]
    if e.get("currency") == "EUR":
        parts[0] += f", converted from €{e['market_value'] / 1e6:.1f}m at {M['eur_to_gbp']} (rate of {M['rate_date']})"
    if "contract_expiry" in e:
        parts.append(f"contract to {e['contract_expiry']}" + (f" ({e['contract_months']} months left{', expiring' if e.get('expiring') else ''})"
                                                               if "contract_months" in e else ""))
    if "annual_wage_gbp" in e:
        parts.append(f"wage about {money(e['annual_wage_gbp'])} a year (estimate, {e['wage_source']})")
    return {"status": "entered", **e, "scout": "; ".join(parts) + ".", "gems_note": None}


def meaning(key: str) -> dict:
    m = v3().metrics.get(key, {})
    return {"plain_name": m.get("plain_name", key), "meaning": m.get("meaning", ""), "technical_name": m.get("technical_name", key)}


def verdict_word(v: str) -> str:
    return v3().lang["verdict_words"].get(v, v.title())


# ---------------------------------------------------------------------------------------------- PAR v2 club figures
def club_par(team_id: int, season: str) -> dict:
    """MVP and dependency from PAR v2 (the leaderboard's numbers), not the v1 club table."""
    P = srv.store_par().par
    d = P[(P.team_id == team_id) & (P.season == season)].sort_values("PAR", ascending=False)
    if d.empty:
        return {}
    m = d.iloc[0]
    pos = d.PAR.clip(lower=0).sum()
    return {"mvp_player_id": int(m.player_id), "mvp": m.player_name, "mvp_group": m.group, "mvp_par": float(m.PAR), "mvp_par_lo": float(m.PAR_lo),
            "mvp_par_hi": float(m.PAR_hi), "par_positive_sum": float(pos), "dependency": float(m.PAR / pos) if pos > 0 else None,
            "par_sum": float(d.PAR.sum())}


# ---------------------------------------------------------------------------------------------- simulator
def level_beat(pid: int) -> dict:
    V = v3()
    r = V.pool[V.pool.player_id == pid]
    if r.empty:
        raise HTTPException(404, "the simulator needs a 2025-26 unit with 900+ minutes")
    x = r.iloc[0]
    g, rep = x.group, V.levels[x.group]
    ok = bool(x.m0_ok) and g != "GK"
    fc = float(x.forecast_p90)
    par38 = (fc - rep) * 38 * V.kb
    lo = (float(x.m0_lo90) - rep) * 38 * V.kb if ok else None
    hi = (float(x.m0_hi90) - rep) * 38 * V.kb if ok else None
    noun = GROUP_NOUN[g]
    if ok:
        scout = (f"Forecast to be worth {n1(par38)} points a season more than a fringe {noun}, {likely(lo, hi)}. "
                 f"That is the same at every club: in our tests a player's level travelled with him.")
    else:
        why = "goalkeepers have no move forecast" if g == "GK" else "he has no earlier seasons for the move model"
        scout = (f"No move forecast ({why}): his own record, pulled toward the position average, is worth {n1(par38)} points a season "
                 f"more than a fringe {noun}. The same at every club.")
    return {"id": "level", "title": "His level per game comes with him", "scout": scout, "flag": None if ok else "no M0 forecast",
            "analyst": {"forecast_p90": fc, "forecast_lo90": fnum(x.m0_lo90) if ok else None, "forecast_hi90": fnum(x.m0_hi90) if ok else None,
                        "replacement_v2_p90": float(rep), "k_x_b": V.kb, "par38": par38, "par38_lo90": lo, "par38_hi90": hi,
                        "basis": x.score_basis, "group": g, "minutes_2025_26": float(x.minutes),
                        "why_same_everywhere": "system fit was tested with 4 pre-registered designs and not proven: the per-90 forecast is not changed by club",
                        "model": "M0 shrinkage forecast (PAR pipeline, pv-v1.2, fitted on 2025-26); PAR v2 replacement level; k amendment 1"}}


def mismatch_word(m: float) -> str:
    w = v3().cfg["simulator"]["mismatch_words"]
    return w["words"][0] if m < w["close_below"] else w["words"][2] if m >= w["very_different_from"] else w["words"][1]


def job_beat(pid: int, team_id: int) -> dict:
    V = v3()
    card = V.scout["cards"].get(str(pid))
    club = dict(V.sim_clubs).get(team_id)
    if club is None:
        raise HTTPException(404, "unknown club for the simulator")
    if card is None:
        return {"id": "job", "title": "His job would change", "scout": "No scouting profile for him yet (it needs a 900-minute unit in current data).",
                "analyst": {"club": club}, "top_user_id": None}
    c = next(c for c in card["clubs"] if c["team_id"] == team_id)
    word = mismatch_word(c["mismatch"])
    band = V.cfg["simulator"]["displacement_band"]
    top = c["top_user"]
    if top is None:
        disp = "No current player in his role there has 900+ minutes, so he would likely be the main ball-user."
        rel = "none"
    elif c["displacement"] > band:
        disp, rel = f"He would likely take over from {top} as the main ball-user in his role.", "ahead"
    elif c["displacement"] < -band:
        disp, rel = f"{top} would likely stay the main ball-user in his role; he would see less of the ball.", "behind"
    else:
        disp, rel = f"He and {top} would likely share the ball.", "share"
    cur = " This is his current club." if c["is_current"] else ""
    tmpl = " (the club has too few players in his role, so the league's average for the role is used)" if c["template_source"] != "team" else ""
    return {"id": "job", "title": "His job would change", "scout": f"At {club} his job would be {word}{tmpl}. {disp}{cur}",
            "top_user_id": c.get("top_user_id"),
            "analyst": {"club": club, "mismatch": c["mismatch"], "mismatch_word": word, "thresholds": V.cfg["simulator"]["mismatch_words"],
                        "template_source": c["template_source"], "template_players": c["template_players"], "top_user": top,
                        "top_user_usage": c["top_user_usage"], "displacement": c["displacement"], "displacement_band": band,
                        "relation": rel, "is_current": c["is_current"], "role": card["role_name"], "note": c["note"]}}


def risk_beat(pid: int) -> dict:
    V = v3()
    card = V.scout["cards"].get(str(pid))
    if card is None or not card.get("risk_flags_top3"):
        return {"id": "risk", "title": "Watch out for", "scout": "No risk profile for him yet.", "analyst": {}}
    k = card["risk_flags_top3"][0]
    r = next(r for r in card["risk"] if r["metric"] == k)
    cut = V.cfg["simulator"]["risk_flag_from_pct"]
    pct = int(r["percentile"])
    phrase = V.lang["scout_risk_phrases"].get(k, r["label"])
    if r["percentile"] >= cut:
        scout = f"Watch out: {phrase}. He is above {pct}% of players in his role on this."
    else:
        scout = f"No big risk flag: his highest is '{phrase}', where he is above {pct}% of players in his role (our flag starts at {cut}%)."
    return {"id": "risk", "title": "Watch out for", "scout": scout,
            "analyst": {"metric": k, "label": r["label"], "value": r["value"], "percentile": r["percentile"], "n_peers": r["n_peers"],
                        "flag_from_pct": cut, "flagged": r["percentile"] >= cut, "exploratory": r.get("exploratory", False)}}


CLUB_VALUE_COPY = ("Quality per game travels with a player; his value to a club depends on how much he'd play, who he'd replace, and how many points a "
                   "goal is worth to that club.")


def mins(x) -> str:
    return f"{int(round(float(x) / 10.0) * 10):,}"


def names(xs: list) -> str:
    return join_words([f"{t['name']} ({mins(t['minutes'])})" for t in xs])


def join_words(xs: list) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def cv_row(pid: int, tid: int):
    V = v3()
    if V.cv is None or (pid, tid) not in V.cv.index:
        return None
    r = V.cv.loc[(pid, tid)]
    d = r.to_dict()
    d["takes"], d["depth"] = json.loads(r.takes), json.loads(r.depth)
    return d


def minutes_summary() -> dict:
    V = v3()
    M = V.cv_minutes
    mc = M["mover_check"]
    return {"kept": M["kept"], "folds_hgb_better": M["folds_hgb_better"], "cv_mean": M["cv_mean"], "cv": M["cv"], "keep_rule": M["keep_rule"],
            "mover_check": {"n": mc["n"], "mae_rule": mc["mae_pipeline"], "mae_same_share": mc["mae_baseline_same_share"],
                            "difference": mc["difference"], "ci95": mc["difference_ci95"], "registered": mc["registered"], "label": mc["label"]},
            "scout": (f"Minutes are a rough guide: on {mc['n']} past transfers our minutes rule was "
                      f"{'less' if mc['difference'] > 0 else 'more'} accurate than assuming a player keeps his old share of minutes."),
            "cv_line": (f"Minutes model: {M['kept']} kept (HistGradientBoosting beat it in {M['folds_hgb_better']} of 5 club-grouped folds; "
                        f"keep rule: all 5). Mean MAE {M['cv_mean']['mae_hgb']:.3f} vs {M['cv_mean']['mae_baseline']:.3f} (share of the group's minutes)."),
            "mover_line": (f"Mover check ({mc['label']}): MAE {mc['mae_pipeline']:.3f} for the rule vs {mc['mae_baseline_same_share']:.3f} for 'same share "
                           f"as before', difference {mc['difference']:+.3f}, 95% [{mc['difference_ci95'][0]:+.3f}, {mc['difference_ci95'][1]:+.3f}]."),
            "amendment": "amendment 1 (playing time carried across clubs, one-slot cap)"}


def minutes_beat(pid: int, club: int) -> dict:
    V = v3()
    r = cv_row(pid, club)
    team = dict(V.sim_clubs).get(club)
    if r is None:
        return {"id": "minutes", "title": "How much he'd play", "scout": "No minutes estimate for this club.", "analyst": {}}
    noun = GROUP_NOUN[r["group"]]
    ms = minutes_summary()
    assume = f"Assumes he plays his usual position ({noun})."
    rng = f"likely between {mins(r['minutes_lo90'])} and {mins(r['minutes_hi90'])}"
    if r["is_current"]:
        scout = f"This is his current club: about {mins(r['minutes'])} minutes a season as a {r['label']}, {rng}."
    elif r["n_group"] == 1:
        scout = (f"{team} have not used a {noun} in {r['squad_season']} so far, so in his usual position there are no minutes to take: "
                 f"{r['label']}.")
    elif r["outranks"] == 0:
        scout = (f"{r['label'].capitalize()}: every {noun} in {team}'s squad rates higher on our forecast, so he would not take anyone's minutes.")
    else:
        scout = (f"{r['label'].capitalize()}: about {mins(r['minutes'])} minutes a season, {rng}. "
                 f"He would take minutes from {names(r['takes'])}.")
    return {"id": "minutes", "title": "How much he'd play", "scout": f"{scout} {assume}", "label": r["label"], "caveat": ms["scout"],
            "analyst": {"slotted_as": r["group"], "label": r["label"], "minutes": r["minutes"], "minutes_lo90": r["minutes_lo90"],
                        "minutes_hi90": r["minutes_hi90"], "model_minutes": r["model_minutes"], "outranked_minutes": r["outranked_minutes"],
                        "rank_in_group": r["rank"], "players_in_group": r["n_group"], "club_slots": r["slots"], "available_minutes": r["available_minutes"],
                        "squad_season": r["squad_season"], "takes": r["takes"], "depth_chart": r["depth"], "is_current": bool(r["is_current"]),
                        "labels": V.cv_cfg["step1_1_minutes"]["d_hypothetical"]["labels"]["basis"], "cv": ms["cv_line"], "mover_check": ms["mover_line"],
                        "rule": V.cv_cfg["step1_2_replaces"]["rule"], "version": ms["amendment"]}}


def adds_beat(pid: int, club: int, par38: float | None = None) -> dict:
    V = v3()
    r = cv_row(pid, club)
    team = dict(V.sim_clubs).get(club)
    title = f"What he adds to {team}"
    if r is None:
        return {"id": "adds", "title": title, "scout": "No club value for this club.", "analyst": {}}
    pc = V.cv_ppg_club[club]
    pts, lo, hi = r["club_points"], r["club_points_lo90"], r["club_points_hi90"]
    if r["is_current"]:
        scout = f"This is his current club, so a move here adds nothing new; see his page for what he is worth to {team} now."
    elif pts <= 0:
        scout = f"No extra points: he would not replace anyone in {team}'s squad in his usual position."
    else:
        scout = f"About {n1(pts)} extra league points a season for {team}, {likely(lo, hi)}."
    mk = market(pid)
    per10 = None
    if mk["status"] == "entered" and not r["is_current"]:
        per10 = pts / (mk["market_value_gbp"] / 1e7)
        scout += f" At {money(mk['market_value_gbp'])} that is about {n1(per10)} points a season for every £10m."
    return {"id": "adds", "title": title, "scout": scout, "club_value_per_10m": per10, "copy": CLUB_VALUE_COPY, "verdict": "DESCRIPTIVE", "verdict_plain": verdict_word("DESCRIPTIVE"),
            "label": "Description: model-derived, not yet validated as a forecast of points",
            "analyst": {"club_points": pts, "club_points_lo90": lo, "club_points_hi90": hi, "upgrade_goals": r["upgrade_goals"],
                        "club_points_per_goal": pc["ppg"], "club_points_per_goal_lo90": pc["ppg_lo90"], "club_points_per_goal_hi90": pc["ppg_hi90"],
                        "league_points_per_goal_b": V.cv_ppg["b"], "poisson_factor": pc["f"], "shrinkage_weight": pc["w"], "ppg_flag": pc["flag"],
                        "forecast_p90": r["forecast_p90"], "takes": r["takes"], "vs_replacement_par38_context": par38,
                        "formula": V.cv_cfg["step1_4_club_value"]["rule"], "version": "club-value v1, amendment 1"}}


def simulate(player: int, club: int) -> dict:
    V = v3()
    x = V.pool[V.pool.player_id == player]
    if x.empty:
        raise HTTPException(404, "the simulator needs a 2025-26 unit with 900+ minutes")
    x = x.iloc[0]
    lv = level_beat(player)
    if V.cv is not None:
        beats = [lv, minutes_beat(player, club), adds_beat(player, club, lv["analyst"]["par38"]), risk_beat(player)]
    else:
        beats = [lv, job_beat(player, club), risk_beat(player)]
    return {"player_id": int(player), "name": x.player_name, "team": x.team, "team_id": int(x.team_id), "group": x.group, "club_id": int(club),
            "club": dict(V.sim_clubs)[club], "beats": beats, "photo": photo_url(player), "initials": initials(x.player_name),
            "copy": CLUB_VALUE_COPY, "job": job_beat(player, club) if V.cv is not None else None, "market": market(player)}


# ---------------------------------------------------------------------------------------------- departure
def departure_sentence(d: dict, mode: str, noun: str) -> dict:
    m = int(round(d["minutes"]))
    o = d["vs_" + mode]
    who = {"replacement": f"a fringe {noun}", "average": f"an average regular {noun}"}.get(mode) or f"{o['named']} ({o['named_team']}, {o['named_season']})"
    lo, hi, pts = o["lo90"], o["hi90"], o["points"]
    if lo > 0:
        sign, out = "lose", f"would likely lose between {n1(lo)} and {n1(hi)} points (best guess {n1(pts)})"
    elif hi < 0:
        sign, out = "gain", f"would likely gain between {n1(-hi)} and {n1(-lo)} points (best guess {n1(-pts)})"
    else:
        sign, out = "unclear", f"would see a change {likely(lo, hi)} points: too close to call"
    return {"mode": mode, "scout": f"If {who} played his {m:,} minutes, {d['team']} {out}.", "sign": sign,
            "analyst": {"points": pts, "lo90": lo, "hi90": hi, "minutes": d["minutes"], "who": who}}


def depth_chart(player: int, season: str, team_id: int) -> dict:
    """the club's real depth chart in his group that season: group-mates ranked by shrunk season value/90 (900 pseudo-minutes toward the
    group-season mean); 'next' = the highest-ranked group-mate ranked below him (config/club_value.json step1_5_app.departure_next)."""
    P = srv.store_par().par
    me = P[(P.player_id == player) & (P.season == season) & (P.team_id == team_id)].sort_values("minutes").iloc[-1]
    G = P[(P.season == season) & (P.group == me.group)]
    gm = G.rating_value.sum() / G.minutes.sum() * 90
    d = G[G.team_id == team_id].copy()
    d["v"] = (d.rating_value + 10 * gm) / (d.minutes + 900) * 90
    d = d.sort_values("v", ascending=False)
    mine = float(d[d.player_id == player].v.iloc[0])
    below = d[(d.player_id != player) & (d.v < mine)]
    chart = [{"player_id": int(r.player_id), "name": r.player_name, "value_p90_shrunk": float(r.v), "minutes": float(r.minutes)} for r in d.itertuples()]
    return {"group": me.group, "chart": chart, "next": None if below.empty else int(below.iloc[0].player_id),
            "rank": int((d.v > mine).sum() + 1)}


def departure(player: int, season: str, team_id: int | None = None, replacement: int | None = None, replacement_season: str | None = None) -> dict:
    d = srv.value_departure(player=player, season=season, team_id=team_id, replacement=replacement, replacement_season=replacement_season)
    P = srv.store_par().par
    row = P[(P.player_id == player) & (P.season == season)]
    if team_id is not None:
        row = row[row.team_id == team_id]
    row = row.sort_values("minutes").iloc[-1]
    g = row.group
    out = {**d, "group": g, "sentences": [departure_sentence(d, "replacement", GROUP_NOUN[g]), departure_sentence(d, "average", GROUP_NOUN[g])]}
    dc = depth_chart(player, season, int(row.team_id))
    out["depth_chart"] = dc
    if dc["next"] is not None:
        dn = srv.value_departure(player=player, season=season, team_id=int(row.team_id), replacement=dc["next"], replacement_season=season)
        o = dn["vs_named"]
        s_ = departure_sentence({**dn, "vs_named": o}, "named", GROUP_NOUN[g])
        s_["mode"] = "next"
        s_["scout"] = s_["scout"].replace(f"If {o['named']} ({o['named_team']}, {o['named_season']})", f"If {o['named']}, next in {d['team']}'s squad,")
        s_["analyst"]["depth_chart"] = dc["chart"]
        out["vs_next"] = o
    else:
        s_ = {"mode": "next", "sign": "unclear", "scout": f"No {GROUP_NOUN[g]} ranks below him in {d['team']}'s squad this season, so there is no next player in line.",
              "analyst": {"depth_chart": dc["chart"]}}
    out["sentences"].append(s_)
    out["market"] = market(player)
    if "vs_named" in d:
        out["sentences"].append(departure_sentence(d, "named", GROUP_NOUN[g]))
    return out


# ---------------------------------------------------------------------------------------------- hub
def story_cards() -> list:
    V = v3()
    S = V.cfg["season"]
    P = srv.store_par()
    R = P.ratings[P.ratings.season == S]
    T = P.par[P.par.season == S].merge(R[["player_id", "team_id", "turnovers_p90_pct", "losses_size_p90_pct", "gains_p90", "losses_p90"]],
                                       on=["player_id", "team_id"], how="inner")
    T["flag_pct"] = T[["turnovers_p90_pct", "losses_size_p90_pct"]].max(axis=1)
    t = T[T.flag_pct >= V.cfg["simulator"]["risk_flag_from_pct"]].sort_values("PAR", ascending=False).iloc[0]
    tk = "turnovers" if t.turnovers_p90_pct >= t.losses_size_p90_pct else "mistakes"
    ratio = t.gains_p90 / -t.losses_p90
    tw = ("gives the ball away more than" if tk == "turnovers" else "loses more value on his mistakes than")
    cards = [{"id": "turnovers", "title": f"Is {t.player_name} worth the {tk}?", "href": f"#/player/{int(t.player_id)}?season={S}",
              "scout": f"He {tw} {int(t.flag_pct)}% of {GROUP_PLURAL[t.group]}, but adds {n1(ratio)} of value for every 1 he loses.",
              "analyst": {"player_id": int(t.player_id), "turnovers_p90_pct": float(t.turnovers_p90_pct), "losses_size_p90_pct": float(t.losses_size_p90_pct),
                          "flag": tk, "flag_pct": float(t.flag_pct), "gains_p90": float(t.gains_p90), "losses_p90": float(t.losses_p90), "ratio": float(ratio),
                          "PAR": float(t.PAR), "rule": V.cfg["stories"]["turnovers"]}}]
    C = srv.store_par().clubs
    best = None
    for tid in C[C.season == S].team_id:
        cp = club_par(int(tid), S)
        if cp and cp["mvp_player_id"] != int(t.player_id) and cp["dependency"] is not None and (best is None or cp["dependency"] > best[1]["dependency"]):
            best = (int(tid), cp)
    tid, cp = best
    team = srv.store().team_name.get(tid)
    d = departure(cp["mvp_player_id"], S, tid)
    cards.append({"id": "departure", "title": f"What if {cp['mvp']} left {team}?", "href": f"#/club/{tid}?season={S}",
                  "scout": f"He carries {round(100 * cp['dependency'])}% of {team}'s squad value. " + d["sentences"][0]["scout"],
                  "analyst": {**cp, "team_id": tid, "departure": d["vs_replacement"], "rule": V.cfg["stories"]["departure"]}})
    D = P.diamonds["2025-26"]
    b = D[D.diamond].sort_values("rank_overall").iloc[0]
    rng = f", {likely(b.score_lo90, b.score_hi90)}" if pd.notna(b.score_lo90) else ""
    cards.append({"id": "bargain", "title": "Find the next hidden gem", "href": "#/transfer",
                  "scout": (f"{b.player_name} ({b.team}, {int(b.age)}) tops our list: forecast to be worth {n1(b.score_par38)} points a season more "
                            f"than a fringe {GROUP_NOUN[b.group]}{rng}."),
                  "analyst": {"player_id": int(b.player_id), "score_par38": float(b.score_par38), "score_lo90": fnum(b.score_lo90),
                              "score_hi90": fnum(b.score_hi90), "age": int(b.age), "rule": V.cfg["stories"]["bargain"]}})
    return cards


def club_style_phrase(row) -> str:
    return " and ".join(p for p in [row.axis1_phrase, row.axis2_phrase] if isinstance(p, str))


def hub() -> dict:
    V = v3()
    S = V.cfg["season"]
    P = srv.store_par()
    R = P.ratings.set_index(["season", "player_id", "team_id"])
    lb = P.par[P.par.season == S].sort_values("PAR", ascending=False).head(10)
    leaders = []
    for i, r in enumerate(lb.itertuples(), 1):
        k = (S, int(r.player_id), int(r.team_id))
        ovr = fnum(R.ovr.get(k)) if k in R.index else None
        leaders.append({"rank": i, "player_id": int(r.player_id), "name": r.player_name, "team": r.team, "team_id": int(r.team_id), "group": r.group,
                        "PAR": float(r.PAR), "PAR_lo": float(r.PAR_lo), "PAR_hi": float(r.PAR_hi), "minutes": float(r.minutes), "ovr": ovr,
                        "initials": initials(r.player_name), "photo": photo_url(r.player_id),
                        "scout": f"Worth {n1(r.PAR)} points to {r.team} over a fringe {GROUP_NOUN[r.group]}, {likely(r.PAR_lo, r.PAR_hi)}."})
    tr = srv.transfer_room("2025-26")
    C = P.clubs[P.clubs.season == S].sort_values("team")
    tiles = []
    for c in C.itertuples():
        cp = club_par(int(c.team_id), S)
        tiles.append({"team_id": int(c.team_id), "team": c.team, "style": club_style_phrase(c), "mvp": cp.get("mvp"),
                      "mvp_player_id": cp.get("mvp_player_id"), "mvp_par": cp.get("mvp_par"), "rank": int(c.rank)})
    teaser = [{"id": f["id"], "title": f["title"], "scout": f["scout"], "verdict": f["verdict"], "verdict_plain": f["verdict_plain"]}
              for f in V.lang["findings"]]
    return {"season": S, "stories": story_cards(), "leaders": leaders, "diamonds": transfer_rows(tr)[:3], "clubs": tiles, "results": teaser,
            "par_version": P.version}


# ---------------------------------------------------------------------------------------------- transfer room
def risk_tag(r: dict) -> dict:
    cut = v3().cfg["simulator"]["risk_flag_from_pct"]
    tags = []
    if r.get("turnovers_pct") is not None and r["turnovers_pct"] >= cut:
        tags.append("Loses the ball often")
    if r.get("unusualness_pct") is not None and r["unusualness_pct"] >= cut:
        tags.append("Unusual profile")
    return {"tags": tags or ["No big risk flag"], "flagged": bool(tags), "cut": cut}


def transfer_rows(tr: dict) -> list:
    out = []
    for r in tr["rows"]:
        noun = GROUP_NOUN[r["group"]]
        rng = f", {likely(r['score_lo90'], r['score_hi90'])}" if r["score_lo90"] is not None else ""
        mk = market(r["player_id"])
        out.append({**r, "initials": initials(r["player_name"]), "photo": photo_url(r["player_id"]), "noun": noun, "risk": risk_tag(r),
                    "market": mk, "price_note": mk["gems_note"],
                    "no_forecast": any("no M0 forecast" in f for f in (r["reliability_flags"] or [])),
                    "scout": f"Forecast to be worth {n1(r['score_par38'])} points a season more than a fringe {noun}{rng}."})
    return out


def transfer(season: str = "2025-26") -> dict:
    tr = srv.transfer_room(season)
    rc = tr["retro_check"]
    diff, ci = rc["difference"]["value"], rc["difference"]["ci95_newcombe"]
    if diff > 0 and ci[0] <= 0:
        banner, verdict = "Early sign: our 2024-25 list did better than other players, but not by enough to prove it.", "EXPLORATORY"
    elif diff > 0:
        banner, verdict = "Our 2024-25 list did better than other players, and the gap is larger than chance alone would give.", "SUCCESS"
    else:
        banner, verdict = "Our 2024-25 list did not do better than other players.", "FAILURE"
    rows = transfer_rows(tr)
    return {**tr, "rows": rows, "title": GEMS, "list_note": GEMS_NOTE if any(r["price_note"] for r in rows) else None,
            "rule": relabel(tr["rule"]), "banner": banner, "banner_verdict": verdict, "banner_verdict_plain": verdict_word(verdict),
            "banner_analyst": {"diamonds": rc["diamonds"], "non_diamonds": rc["non_diamonds"], "difference": diff, "ci95": ci}}


def bargains() -> dict:
    """Bargains (value for money) tab: 'Waiting for market values' until src/bargains.py has run; then cards (DESCRIPTIVE)."""
    M = market_data()
    rules = json.loads((ROOT / "config" / "bargains.json").read_text(encoding="utf-8"))
    tmpl = ROOT / "data" / "market" / "market_values_template.csv"
    base = {"title": "Bargains (value for money)", "verdict": "DESCRIPTIVE", "verdict_plain": verdict_word("DESCRIPTIVE"),
            "label": "Description: value for money from our forecast and the entered market values; not validated.",
            "rules": rules["rules"]["tiers"], "settings_sha256": rules["settings_sha256"]}
    if M is None:
        return {**base, "status": "waiting", "message": "Waiting for market values",
                "detail": ("Market values, contracts and wages are entered by hand: fill data/market/market_values_template.csv, save it as "
                           "data/market/market_values.csv, check it with python src/market_check.py check FILE, set the EUR to GBP rate in "
                           "config/bargains.json and run python src/bargains.py."),
                "template_rows": max(0, sum(1 for _ in open(tmpl, encoding="utf-8-sig")) - 1) if tmpl.exists() else 0, "rows": []}
    V = v3()
    pool = V.pool.set_index("player_id")
    rows = []
    for pid, e in M["players"].items():
        pid = int(pid)
        if "market_value_gbp" not in e or pid not in pool.index:
            continue
        x = pool.loc[pid]
        mk = market(pid)
        rows.append({"player_id": pid, "player_name": x.player_name, "team": x.team, "team_id": int(x.team_id), "group": x.group, "age": fnum(x.age),
                     "initials": initials(x.player_name), "photo": photo_url(pid), "tier": e.get("tier"), "par38": e.get("par38"),
                     "value_for_money": e.get("value_for_money"), "plain": e.get("plain"), "market": mk,
                     "scout": (f"{e['plain'][0].upper() + e['plain'][1:]}." if e.get("plain") else "No forecast.")})
    order = {"Bargain": 0, "Fair price": 1, "Premium": 2, "Not recommended on performance": 3, None: 4}
    rows.sort(key=lambda r: (order.get(r["tier"], 4), -(r["value_for_money"] or -1e9)))
    return {**base, "status": "ready", "rows": rows, "tiers": M["tiers"], "quartiles": M["quartiles"], "eur_to_gbp": M["eur_to_gbp"],
            "rate_date": M["rate_date"], "n_with_value": M["n_with_value"]}


# ---------------------------------------------------------------------------------------------- player
def hidden_in_scout(rel, label=None, key=None, strict=False) -> bool:
    """Scout view hides measures whose split-half reliability is below 0.4. strict (position panels): a panel measure with no
    measured reliability is hidden too; overview figures without a reliability study (PAR, risk ratio) are shown."""
    c = v3().cfg["scout_view"]
    if key in c["always_shown"]:
        return False
    if rel is None or (isinstance(rel, float) and math.isnan(rel)):
        return strict or label == "low"
    return rel < c["hide_reliability_below"]


def item(key, value, scout, analyst=None, rel=None, rel_label=None, lo=None, hi=None, **kw) -> dict:
    return {"key": key, **meaning(key), "value": fnum(value), "lo": fnum(lo), "hi": fnum(hi), "scout": scout, "analyst": analyst or {},
            "reliability": fnum(rel), "reliability_label": rel_label, "scout_hidden": hidden_in_scout(fnum(rel), rel_label, key), **kw}


def _rel(metric, group):
    r = srv.store2().rel.get((metric, group))
    if r is None:
        return None, None
    return (None if r.reliability != r.reliability else float(r.reliability)), r.label


def risk_reward(rr, group) -> dict:
    words = v3().cfg["risk_reward"]["words"]
    ratio = float(rr.gains_p90 / -rr.losses_p90)
    w = next(w for t, w in words if ratio >= t)
    return item("risk_ratio", ratio, f"{w}: he adds {n1(ratio)} of value for every 1 his failed actions cost.",
                {"gains_p90": float(rr.gains_p90), "losses_p90": float(rr.losses_p90), "ratio": ratio, "word": w, "rule": words,
                 "gains_p90_pct": fnum(rr.gains_p90_pct), "losses_size_p90_pct": fnum(rr.losses_size_p90_pct),
                 "turnovers_p90": fnum(rr.turnovers_p90), "turnovers_p90_pct": fnum(rr.turnovers_p90_pct)},
                word=w, gains=float(rr.gains_p90), losses=float(-rr.losses_p90))


def chance_word(x: float) -> str:
    c = v3().cfg["chance_quality_words"]
    return c["words"][0] if x >= c["good_from"] else c["words"][1] if x >= c["average_from"] else c["words"][2]


def player(pid: int, season: str | None = None, view: str = "scout") -> dict:
    S0 = srv.store()
    if pid not in S0.player_name:
        raise HTTPException(404, "unknown player")
    P = srv.store_par()
    rows = P.par[P.par.player_id == pid]
    seasons = sorted(rows.season.unique())
    if season is None:
        season = "2025-26" if "2025-26" in seasons else (seasons[-1] if seasons else None)
    name = S0.player_name[pid]
    age = S0.ages[S0.ages.player_id == pid]
    out = {"player_id": pid, "name": name, "initials": initials(name), "photo": photo_url(pid), "age": None if age.empty else int(age.age.iloc[0]),
           "seasons": seasons, "season": season, "view": view, "has_scouting": str(pid) in S0.scout["cards"],
           "in_simulator": bool((v3().pool.player_id == pid).any()), "sections": [], "market": market(pid)}
    if season is None or rows[rows.season == season].empty:
        out["note"] = "No 900-minute-style PAR unit for this player; see the Details tab for his position panel."
        return out
    r = rows[rows.season == season].sort_values("minutes").iloc[-1]
    tid, g, noun = int(r.team_id), r.group, GROUP_NOUN[r.group]
    out.update({"team": r.team, "team_id": tid, "group": g, "noun": noun, "minutes": float(r.minutes)})
    # game card
    rt = P.ratings[(P.ratings.season == season) & (P.ratings.player_id == pid) & (P.ratings.team_id == tid)]
    sc = P.scout[(P.scout.season == season) & (P.scout.player_id == pid) & (P.scout.team_id == tid)]
    card = {"ovr": None, "blocks": []}
    if len(rt):
        x = rt.iloc[0]
        card.update({"ovr": fnum(x.ovr), "ovr_lo90": fnum(x.ovr_lo90), "ovr_hi90": fnum(x.ovr_hi90), "low_minutes": bool(x.low_minutes),
                     "ovr_scout": None if pd.isna(x.ovr) else f"Overall {int(x.ovr)}, {likely(x.ovr_lo90, x.ovr_hi90, lambda v: str(int(v)))}.",
                     "blocks": [{"block": c.split("::", 1)[1], "rating": float(v)} for c, v in x.items() if c.startswith("block::") and pd.notna(v)]})
    if len(sc):
        card["summary"] = sc.iloc[0].scout
        card["summary_template"] = sc.iloc[0].template
        card["summary_analyst"] = json.loads(sc.iloc[0].analyst)
    out["card"] = card
    out["par"] = item("PAR", r.PAR, f"Worth {n1(r.PAR)} points to {r.team} over a fringe {noun} in his {int(round(r.minutes)):,} minutes, "
                                    f"{likely(r.PAR_lo, r.PAR_hi)}.",
                      {"PAR": float(r.PAR), "PAR_lo": float(r.PAR_lo), "PAR_hi": float(r.PAR_hi), "PAA": float(r.PAA), "PAR_per38": float(r.PAR_per38),
                       "value_p90": float(r.value_p90), "replacement_p90": float(r.replacement_p90), "version": "PAR v2"},
                      lo=r.PAR_lo, hi=r.PAR_hi)
    secs = out["sections"]
    # risk vs reward
    if g != "GK" and len(rt) and pd.notna(rt.iloc[0].gains_p90):
        secs.append({"id": "risk_reward", "title": "Risk vs reward", "items": [risk_reward(rt.iloc[0], g)]})
    # attacks he ends (promising attacks ended)
    X = srv.store_v2x()
    if X is not None and g != "GK":
        pr = X.prom[(X.prom.player_id == pid) & (X.prom.season == season)]
        rel = X.psum["reliability"]
        if len(pr):
            p = pr.iloc[0]
            its = [item("ended_p90", p.ended_p90, f"{n2(p.ended_p90)} attacks per 90 that reached a dangerous area ended with his lost ball or failed "
                                                  f"action (more than {int(p.ended_p90_pct)}% of regulars).",
                        {"ended_p90": float(p.ended_p90), "ended_per100": float(p.ended_per100), "pct": float(p.ended_p90_pct),
                         "threshold": X.psum["threshold"]["chosen"], "split_half_r": rel["ended_p90"]["r"]}, rel=rel["ended_p90"]["r"]),
                   item("above_p90", p.above_p90, f"{n2(abs(p.above_p90))} per 90 {'more' if p.above_p90 > 0 else 'fewer'} than expected from his "
                                                  f"situations, {likely(p.above_p90_lo, p.above_p90_hi, n2)}.",
                        {"ended_p90": float(p.ended_p90), "exp_p90": float(p.exp_p90), "above_p90": float(p.above_p90),
                         "above_p90_lo": float(p.above_p90_lo), "above_p90_hi": float(p.above_p90_hi), "pct": float(p.above_p90_pct),
                         "split_half_r": rel["above_p90"]["r"], "model": "calibrated HGB, kept by the keep rule"},
                        rel=rel["above_p90"]["r"], lo=p.above_p90_lo, hi=p.above_p90_hi)]
            secs.append({"id": "promising", "title": "Attacks he ends",
                         "note": "Attacks that reached a dangerous area (P(scores) reached the chosen threshold) and ended without a shot on his action.",
                         "analyst_note": (f"Split-half reliability: ended per 90 r {rel['ended_p90']['r']:.2f}; above expected r {rel['above_p90']['r']:.2f} "
                                          "(below 0.4: hidden in Scout view)."), "items": its})
    # npxG
    nx = srv.npxg_card(season, pid, tid)
    if nx and g != "GK" and nx["np_shots"]:
        r1, l1 = _rel("npxg_p90", g)
        r2, l2 = _rel("xg_per_shot", g)
        r3, l3 = _rel("goals_minus_xg_p90", g)
        gm = nx["goals_minus_npxg"]
        secs.append({"id": "npxg", "title": "Shooting (penalties excluded)", "items": [
            item("npxg_p90", nx["npxg_p90"], f"{n2(nx['npxg_p90'])} expected goals per 90 from his own shots.", nx, rel=r1, rel_label=l1),
            item("npxg_per_shot", nx["npxg_per_shot"], f"{n2(nx['npxg_per_shot'])} expected goals per shot: "
                                                       f"{chance_word(nx['npxg_per_shot'])} chances on average.",
                 nx, rel=r2, rel_label=l2),
            item("goals_minus_npxg", gm, f"Scored {n1(abs(gm))} {'more' if gm >= 0 else 'fewer'} goals than his chances were worth, "
                                         f"{likely(nx['goals_minus_npxg_lo90'], nx['goals_minus_npxg_hi90'])}.", nx, rel=r3, rel_label=l3,
                 lo=nx["goals_minus_npxg_lo90"], hi=nx["goals_minus_npxg_hi90"])]})
    # transitions (Analyst view only; flagged unreliable except final third)
    if X is not None and view == "analyst":
        t = X.trp[(X.trp.player_id == pid) & (X.trp.season == season)]
        if len(t):
            t0 = t.iloc[0]
            pr_ = X.tsum["units"]["player_reliability"]
            its = []
            for k in ["regain5", "progression_m", "final_third", "box", "foul10", "scramble_x", "shot_a", "xg_a"]:
                its.append(item(f"above_{k}", t0[f"above_{k}"], None, {"actual": fnum(t0.get(f"{k}_rate")), "expected": fnum(t0.get(f"exp_{k}_rate")),
                                                                        "pct": fnum(t0.get(f"above_{k}_pct"))},
                                rel=pr_[k]["r"], lo=t0.get(f"above_{k}_lo"), hi=t0.get(f"above_{k}_hi"),
                                flag=None if k in v3().cfg["transitions"]["player_reliable"] else "unreliable (split-half r < 0.4)"))
            secs.append({"id": "transitions", "title": "After he loses the ball (Analyst only)", "note": X.tsum["off_ball_note"],
                         "turnovers": int(t0.n), "items": its})
    if view == "scout":
        for s_ in secs:
            s_["items"] = [i for i in s_["items"] if not i["scout_hidden"]]
        out["sections"] = [s_ for s_ in secs if s_["items"]]
    return out


def player_details(pid: int, season: str | None = None, view: str = "scout") -> dict:
    P = srv.position_panel(pid, season, None, maps=True)
    always = v3().cfg["scout_view"]["always_shown"]

    def keep(i):
        hid = hidden_in_scout(i.get("reliability"), i.get("reliability_label"), i["metric"], strict=True)
        i["scout_hidden"] = hid
        i["plain"] = meaning(i["metric"])["plain_name"]
        i["plain_meaning"] = meaning(i["metric"])["meaning"]
        if i["metric"] in always:
            i["note"] = v3().cfg["scout_view"]["always_shown_note"]
        return view != "scout" or not hid

    for b in P["blocks"]:
        b["items"] = [i for i in b["items"] if keep(i)]
    P["shown_separately"] = [i for i in P["shown_separately"] if keep(i)]
    P["more"] = [i for i in P["more"] if keep(i)]
    P["view"] = view
    return P


# ---------------------------------------------------------------------------------------------- club
def club(team_id: int, season: str | None = None, view: str = "scout") -> dict:
    V = v3()
    P = srv.store_par()
    C = P.clubs[P.clubs.team_id == team_id]
    if C.empty:
        raise HTTPException(404, "unknown club")
    seasons = sorted(C.season.unique())
    season = season or (V.cfg["season"] if V.cfg["season"] in seasons else seasons[-1])
    c = C[C.season == season]
    if c.empty:
        raise HTTPException(404, "club not in that season")
    c = c.iloc[0]
    S0 = srv.store()
    t = next(t for t in S0.teams_j["teams"] if t["team_id"] == team_id)
    mgr = [m for m in t["manager_spells"] if m["season"] == season]
    cp = club_par(team_id, season)
    pos = P.pos[(P.pos.team_id == team_id) & (P.pos.season == season)]
    weak = pos[pos.ranked].sort_values("points_per38").head(3)
    need = weak.iloc[0].group if len(weak) else None
    style = club_style_phrase(c)
    dep = cp.get("dependency")
    sentence = (f"{c.team} {style}, leans on {cp['mvp']} for {round(100 * dep)}% of the squad's value"
                + (f" and most needs a better {GROUP_NOUN[need]}." if need else "."))
    # XI board
    rows = P.par[(P.par.team_id == team_id) & (P.par.season == season)].sort_values("minutes", ascending=False)
    used, xi = set(), []
    for grp, n in V.cfg["club_xi"]["slots"]:
        for j in range(n):
            pick, oop = None, False
            for gg in [grp] + V.cfg["club_xi"]["fallback"][grp]:
                cand = rows[(rows.group == gg) & ~rows.player_id.isin(used)]
                if len(cand):
                    pick, oop = cand.iloc[0], gg != grp
                    break
            if pick is None:
                xi.append({"slot": grp, "index": j, "player_id": None})
                continue
            used.add(pick.player_id)
            xi.append({"slot": grp, "index": j, "player_id": int(pick.player_id), "name": pick.player_name, "initials": initials(pick.player_name),
                       "group": pick.group, "minutes": float(pick.minutes), "PAR": float(pick.PAR), "PAR_lo": float(pick.PAR_lo),
                       "PAR_hi": float(pick.PAR_hi), "out_of_position": oop, "photo": photo_url(pick.player_id)})
    # where to strengthen + matching diamonds (outside the big six)
    D = P.diamonds["2025-26"]
    D = D[D.diamond & ~D.team.isin(V.cfg["big_six"]) & (D.team_id != team_id)]
    strengthen = []
    CV = V.cv.reset_index() if V.cv is not None else None
    in_cv = CV is not None and (CV.team_id == team_id).any()

    def cvv(pid):
        r = cv_row(int(pid), team_id) if in_cv else None
        return None if r is None else {"club_points": r["club_points"], "club_points_lo90": r["club_points_lo90"], "club_points_hi90": r["club_points_hi90"],
                                       "minutes": r["minutes"], "label": r["label"]}

    for w in weak.itertuples():
        m = D[D.group == w.group].sort_values("score_par38", ascending=False).head(2)
        best = []
        if in_cv:
            b = CV[(CV.team_id == team_id) & (CV.group == w.group) & ~CV.is_current].sort_values("club_points", ascending=False).head(3)
            names_ = V.pool.set_index("player_id")
            best = [{"player_id": int(x.player_id), "name": names_.player_name.get(x.player_id), "team": names_.team.get(x.player_id),
                     "initials": initials(names_.player_name.get(x.player_id)), "club_points": float(x.club_points), "club_points_lo90": float(x.club_points_lo90),
                     "club_points_hi90": float(x.club_points_hi90), "minutes": float(x.minutes), "label": x.label} for x in b.itertuples()]
        strengthen.append({"group": w.group, "noun": GROUP_NOUN[w.group], "points_per38": float(w.points_per38),
                           "scout": f"{GROUP_PLURAL[w.group].capitalize()}: {n1(abs(w.points_per38))} points a season "
                                    f"{'below' if w.points_per38 < 0 else 'above'} a league-average group.",
                           "best_value": best, "bargains": club_bargains(team_id, w.group, cvv),
                           "diamonds": [{"player_id": int(x.player_id), "name": x.player_name, "team": x.team, "age": int(x.age),
                                         "score_par38": float(x.score_par38), "initials": initials(x.player_name), "club_value": cvv(x.player_id),
                                         "price_note": market(x.player_id)["gems_note"]}
                                        for x in m.itertuples()]})
    # rest defence (descriptive, moderate reliability)
    X = srv.store_v2x()
    rest = None
    if X is not None:
        rd = X.rest[X.rest.season == season].copy()
        if (rd.team_id == team_id).any():
            tr_ = X.tsum["units"]["team_reliability"]
            x = rd[rd.team_id == team_id].iloc[0]
            its = []
            for k, unit, f in [("shot_a", "shots", n1), ("xg_a", "npxG", n2)]:
                v = float(x[f"above_{k}"])
                rank = int((rd[f"above_{k}"] < v).sum() + 1)
                its.append(item(f"above_{k}", v, f"After losing the ball they conceded {f(abs(v))} {'fewer' if v < 0 else 'more'} {unit} per 100 turnovers "
                                                 f"than the turnover spots predicted ({rank} of {len(rd)}, 1 = fewest).",
                                {"actual_rate": float(x[f"{k}_rate"]), "expected_rate": float(x[f"exp_{k}_rate"]), "above": v,
                                 "lo90": float(x[f"above_{k}_lo"]), "hi90": float(x[f"above_{k}_hi"]), "rank": rank, "n_teams": len(rd),
                                 "split_half_r": tr_[k]["r"]}, rel=tr_[k]["r"], lo=x[f"above_{k}_lo"], hi=x[f"above_{k}_hi"], rank=rank))
            rest = {"label": V.cfg["transitions"]["team_label"], "verdict_plain": verdict_word("DESCRIPTIVE"), "note": X.tsum["off_ball_note"],
                    "turnovers": int(x.n), "items": its,
                    "analyst": {"rest_defence_score": float(x.rest_defence_score), "rest_defence_rank": int(x.rest_defence_rank),
                                "all": {k: float(x[f"above_{k}"]) for k in ["regain5", "progression_m", "final_third", "box", "foul10", "scramble_x", "shot_a", "xg_a"]},
                                "team_reliability": tr_}}
    colours = V.clubs.get(team_id, {})
    return {"team_id": team_id, "team": c.team, "season": season, "seasons": seasons, "partial": bool(c.partial), "colours": colours,
            "managers": [m["manager"] for m in mgr], "tags": [p for p in [c.axis1_phrase, c.axis2_phrase, c.axis3_phrase, c.axis4_phrase, c.axis5_phrase]
                                                              if isinstance(p, str)],
            "sentence": sentence, "sentence_analyst": {"style": style, **cp, "need": need, "weak": rec(weak)},
            "table": {"rank": int(c["rank"]), "points": float(c.points), "gd": float(c.gd), "npxgd": fnum(c.npxgd), "matches": int(c.matches)},
            "xi": xi, "formation": V.cfg["club_xi"]["formation"], "mvp": cp, "strengthen": strengthen, "rest_defence": rest,
            "club_value": {"available": bool(in_cv), "squad_season": "2026-27", "copy": CLUB_VALUE_COPY, "verdict_plain": verdict_word("DESCRIPTIVE"),
                           "ppg": V.cv_ppg_club.get(team_id) if V.cv is not None else None,
                           "note": "Club value uses the current squad (2026-27, rounds 1-10) whatever season is shown above."},
            "analyst": {"archetype": c.archetype, "axes": {f"axis{i}": {"z": fnum(c[f"axis{i}_z"]), "phrase": c[f"axis{i}_phrase"]} for i in range(1, 6)},
                        "axis_names": S0.teams_j["axis_names"], "par_sum": cp.get("par_sum"), "positions": rec(pos)}}


def club_bargains(team_id: int, group: str, cvv) -> list:
    """players of the group tiered 'Bargain' (market data entered), not at the club, with their club value here (and per GBP 10m)."""
    M = market_data()
    if M is None:
        return []
    V = v3()
    pool = V.pool.set_index("player_id")
    out = []
    for pid, e in M["players"].items():
        pid = int(pid)
        if e.get("tier") != "Bargain" or pid not in pool.index or pool.loc[pid].group != group or int(pool.loc[pid].team_id) == team_id:
            continue
        c = cvv(pid)
        out.append({"player_id": pid, "name": pool.loc[pid].player_name, "team": pool.loc[pid].team, "initials": initials(pool.loc[pid].player_name),
                    "market_value_gbp": e["market_value_gbp"], "value_source": e["value_source"], "value_date": e["value_date"], "club_value": c,
                    "club_value_per_10m": (c["club_points"] / (e["market_value_gbp"] / 1e7)) if c else None, "plain": e.get("plain")})
    out.sort(key=lambda x: -(x["club_value_per_10m"] if x["club_value_per_10m"] is not None else -1e9))
    return out[:3]


def rec(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


# ---------------------------------------------------------------------------------------------- results, search, meta
def results() -> dict:
    V = v3()
    M = srv.store().models_j
    mods = {m["id"]: m for m in M["models"]}
    out = []
    for f in V.lang["findings"]:
        ref = V.results["hash_ref"].get(f["id"])
        sref = V.results["settings_ref"].get(f["id"])
        h = None
        if ref and ref in mods:
            h = {"hash": mods[ref].get("hash"), "label": mods[ref].get("hash_label"), "model": mods[ref]["name"]}
        elif sref and (ROOT / sref).exists():
            import hashlib
            h = {"hash": hashlib.sha256((ROOT / sref).read_bytes()).hexdigest(), "label": f"settings sha256 ({sref})", "model": sref}
        out.append({**f, "why": V.results["why"].get(f["id"], ""), "registration": h})
    links = [{"href": "/report", "label": "Technical report (methods, every result, provenance of every number)"},
             {"href": "#/cards", "label": "Game cards: every player with a 900-minute season"},
             {"href": "#/findings", "label": "Findings and system-fit results (charts)"}, {"href": "#/teams", "label": "Teams: style over the season"},
             {"href": "#/matches", "label": "Matches: actions and possession replays"}, {"href": "#/movers", "label": "Movers: the mover test"},
             {"href": "#/models", "label": "Models: validation and model cards"}, {"href": "#/value", "label": "Value to the club (PAR tables)"},
             {"href": "#/players", "label": "Player position panels (v2 page)"}, {"href": "#/scouting", "label": "At another club (v2 page)"},
             {"href": "#/compare", "label": "Compare (v2 page)"}]
    return {"findings": out, "pending": M["pending"], "confirmatory_scored": M["confirmatory_scored"], "links": links,
            "data_limit": srv.store().meta["data_limit"], "language_version": V.lang["version"]}


def search(q: str) -> dict:
    key = srv.fold(q.strip())
    pl = srv.players(search=q, limit=8)["results"] if key else []
    V = v3()
    clubs = [{"team_id": c["team_id"], "team": c["team"], "colours": V.clubs.get(c["team_id"])} for c in srv.store().teams_j["teams"]
             if key and key in srv.fold(c["team"])]
    return {"query": q, "players": [{**p, "initials": initials(p["name"])} for p in pl], "clubs": clubs}


def meta() -> dict:
    V = v3()
    return {"verdict_words": V.lang["verdict_words"], "metrics": V.metrics, "clubs": V.clubs, "scout_view": V.cfg["scout_view"],
            "season": V.cfg["season"], "group_noun": GROUP_NOUN, "language_version": V.lang["version"], "data_limit": srv.store().meta["data_limit"],
            "off_ball_note": V.lang.get("off_ball_note")}


def sim_options() -> dict:
    V = v3()
    pl = V.pool.sort_values("player_name")
    return {"players": [{"player_id": int(r.player_id), "name": r.player_name, "team": r.team, "group": r.group, "key": srv.fold(r.player_name),
                         "has_card": str(int(r.player_id)) in V.scout["cards"], "forecast": bool(r.m0_ok) and r.group != "GK"}
                        for r in pl.itertuples()],
            "clubs": [{"team_id": t, "team": n} for t, n in V.sim_clubs], "rule": V.cfg["simulator"], "copy": CLUB_VALUE_COPY}


# ---------------------------------------------------------------------------------------------- game cards (every 900-minute player)
def _card_data():
    import sys
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import card_data
    return card_data


def card_view(pid: int) -> dict:
    cd = _card_data()
    try:
        c = cd.card(pid, market_file=MARKET_DIR / "bargains.json")
    except KeyError:
        raise HTTPException(404, "no 900-minute unit for this player")
    c.pop("photo_file", None)
    c["photo"] = photo_url(pid)
    c["market_info"] = market(pid)
    c["ovr_scout"] = f"Overall {int(c['ovr'])}, likely between {int(c['ovr_lo90'])} and {int(c['ovr_hi90'])}."
    return c


def cards(team_id: int | None = None) -> dict:
    cd = _card_data()
    E = cd.eligible()
    teams = E.drop_duplicates("team_id")[["team_id", "team"]].sort_values("team")
    sel = E if team_id is None else E[E.team_id == team_id]
    return {"n": int(len(E)), "teams": [{"team_id": int(t), "team": n, "n": int((E.team_id == t).sum())} for t, n in zip(teams.team_id, teams.team)],
            "team_id": team_id, "cards": [card_view(int(p)) for p in sel.player_id], "rule": cd.__doc__.strip().splitlines()[0]}


# ---------------------------------------------------------------------------------------------- homepage
SYSTEM_DESIGNS = ["sf_v1", "movers", "sf_v2_iv", "sf_v2_es"]           # the four system-fit designs (findings card "system")
TRY = [("player", "Bruno Fernandes"), ("club", "Arsenal"), ("player", "Adam Wharton")]


def home() -> dict:
    """Homepage view model: hero cards (top PAR v2 player of 2025-26, top diamond), 'Try' chips and three data-generated stories."""
    V = v3()
    S = V.cfg["season"]
    P = srv.store_par()
    top = P.par[P.par.season == S].sort_values("PAR", ascending=False).iloc[0]
    D = P.diamonds["2025-26"]
    dia = D[D.diamond].sort_values("rank_overall")
    d0 = dia.iloc[0]
    # story 1: the top-PAR player's risk / reward
    rt = P.ratings[(P.ratings.season == S) & (P.ratings.player_id == top.player_id) & (P.ratings.team_id == top.team_id)].iloc[0]
    rr = risk_reward(rt, top.group)
    s1 = {"id": "risk", "tab": "Risk vs reward", "title": f"{top.player_name}: worth the risk?",
          "scout": (f"{top.player_name} was the most valuable player to his club in {S}: worth {n1(top.PAR)} points to {top.team} over a fringe "
                    f"{GROUP_NOUN[top.group]}, {likely(top.PAR_lo, top.PAR_hi)}. {rr['word']}: he adds {n1(rr['value'])} of value for every 1 "
                    f"his failed actions cost."),
          "analyst": {"player_id": int(top.player_id), "PAR": float(top.PAR), "PAR_lo": float(top.PAR_lo), "PAR_hi": float(top.PAR_hi),
                      **rr["analyst"]}, "href": f"#/player/{int(top.player_id)}?season={S}"}
    # story 2: the system-fit answer, from the recorded verdicts
    mods = {m["id"]: m for m in srv.store().models_j["models"]}
    vs = [mods[k]["verdict"] for k in SYSTEM_DESIGNS]
    counts = {w: vs.count(w) for w in dict.fromkeys(vs)}
    parts = [f"{n} {verdict_word(w)}" for w, n in counts.items()]
    sh = next(f for f in V.lang["findings"] if f["id"] == "shrinkage")
    s2 = {"id": "system", "tab": "Does the system matter?", "title": "Does the team's system change a player's value?",
          "scout": (f"We tested it with {len(SYSTEM_DESIGNS)} pre-registered designs: {', '.join(parts)}. No design found that the team's system "
                    f"changes how much value a player adds. {sh['scout']} ({sh['verdict_plain']})"),
          "analyst": {"designs": {mods[k]["name"]: mods[k]["verdict"] for k in SYSTEM_DESIGNS}, "counts": counts, "shrinkage": sh["analyst"]},
          "href": "#/results"}
    # story 3: the top diamonds, with the retro check's status
    tr = transfer("2025-26")
    names = [f"{r.player_name} ({r.team}, {int(r.age)})" for r in dia.head(3).itertuples()]
    s3 = {"id": "diamonds", "tab": "Hidden gems", "title": "Where the hidden gems are",
          "scout": (f"Our top three hidden gems (by performance) outside the big six: {', '.join(names)}. Last season's list did better than other players: "
                    f"{tr['banner_verdict_plain'].lower()}, {'not proven' if tr['banner_verdict'] == 'EXPLORATORY' else 'proven' if tr['banner_verdict'] == 'SUCCESS' else 'it did not'}." + (f" {GEMS_NOTE}" if any(market(int(r.player_id))["gems_note"] for r in dia.head(3).itertuples()) else "")),
          "analyst": {"top3": [{"player_id": int(r.player_id), "name": r.player_name, "score_par38": float(r.score_par38)} for r in dia.head(3).itertuples()],
                      "retro": tr["banner_analyst"], "banner_verdict": tr["banner_verdict"]}, "href": "#/transfer"}
    tries = []
    for kind, name in TRY:
        if kind == "player":
            pid = next((p for p, n in srv.store().player_name.items() if n == name), None)
            tries.append({"label": name, "href": f"#/player/{pid}"})
        else:
            tid = next(t["team_id"] for t in srv.store().teams_j["teams"] if t["team"] == name)
            tries.append({"label": name, "href": f"#/club/{tid}", "team_id": tid})
    return {"season": S, "hero": {"top_player": int(top.player_id), "top_diamond": int(d0.player_id), "season": S},
            "stories": [s1, s2, s3], "try": tries, "verdicts": [verdict_word(v) for v in ("SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY")],
            "verdict_keys": ["SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY"]}


# ---------------------------------------------------------------------------------------------- routes
def register(app, server_module):
    global srv
    srv = server_module
    js = server_module.js

    @app.get("/v3/meta")
    def _meta():
        return js(meta())

    @app.get("/v3/search")
    def _search(q: str = Query("", max_length=60)):
        return js(search(q))

    @app.get("/v3/hub")
    def _hub():
        return js(hub())

    @app.get("/v3/home")
    def _home():
        return js(home())

    @app.get("/v3/sim-options")
    def _sim_options():
        return js(sim_options())

    @app.get("/v3/simulate")
    def _simulate(player: int, club: int):
        return js(simulate(player, club))

    @app.get("/v3/results")
    def _results():
        return js(results())

    @app.get("/v3/transfer")
    def _transfer(season: str = "2025-26"):
        return js(transfer(season))

    @app.get("/v3/cards")
    def _cards(team_id: int | None = None):
        return js(cards(team_id))

    @app.get("/v3/card/{pid}")
    def _card(pid: int):
        return js(card_view(pid))

    @app.get("/v3/bargains")
    def _bargains():
        return js(bargains())

    @app.get("/v3/departure")
    def _dep(player: int, season: str, team_id: int | None = None, replacement: int | None = None, replacement_season: str | None = None):
        return js(departure(player, season, team_id, replacement, replacement_season))

    @app.get("/v3/player/{pid}")
    def _player(pid: int, season: str | None = None, view: str = Query("scout", pattern="^(scout|analyst)$")):
        return js(player(pid, season, view))

    @app.get("/v3/player/{pid}/details")
    def _details(pid: int, season: str | None = None, view: str = Query("scout", pattern="^(scout|analyst)$")):
        return js(player_details(pid, season, view))

    @app.get("/v3/club/{team_id}")
    def _club(team_id: int, season: str | None = None, view: str = Query("scout", pattern="^(scout|analyst)$")):
        return js(club(team_id, season, view))
