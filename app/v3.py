"""App v3 "Matchday" API: story beats and plain sentences generated from frozen outputs (read-only, GET only).

Every sentence comes with the Analyst numbers it was written from ("analyst"), so tests can check that the words follow the
numbers. Rules: config/app_v3.json. Words: app/content/plain_language_v3.json. Data: the existing app stores plus app/data/v3/
(app/build_data_v3.py). Registered on the main FastAPI app by server.py (register()).

Endpoints: /v3/meta, /v3/search, /v3/hub, /v3/sim-options, /v3/simulate, /v3/departure, /v3/player/{pid},
/v3/player/{pid}/details, /v3/club/{tid}, /v3/transfer, /v3/results.
"""
import json
import math
import re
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
PRICE_MISSING = "Value not available"
VALUE_LABEL, WAGE_LABEL = "Estimated value (FootballTransfers)", "Estimated wage (Salary Sport)"
YOUNG_NOTE = "FootballTransfers estimates tend to value young players highly, so young players are less likely to show as bargains."


def relabel(t):
    """'Diamonds' -> 'Hidden gems' in app text (frozen content files are not edited; the label is applied when served)."""
    if not isinstance(t, str):
        return t
    for a, b in (("Diamonds", "Hidden gems"), ("diamonds", "hidden gems"), ("Diamond", "Hidden gem"), ("diamond", "hidden gem")):
        t = t.replace(a, b)
    return t


def _plain_summary(x, n=4):
    """A model's summary numbers as plain text (keys with spaces, not a JSON dump)."""
    if isinstance(x, dict):
        return ", ".join(f"{str(k).replace('_', ' ')}: {_plain_summary(v, n)}" for k, v in x.items())
    if isinstance(x, list):
        return "[" + ", ".join(_plain_summary(v, n) for v in x) + "]"
    if isinstance(x, float):
        return f"{x:.{n}f}"
    return str(x)


# v3.4 wording audit (M5), applied when served; the content files are not edited.
V3_PREVIOUS_SAMPLE = ("{name}: met its pre-registered criterion, but on a sample we had already used, not on fresh matches; "
                      "robustness checks are exploratory.")
FINAL_SCOUT = {
    "model:xg": "xG (xg-v1) passed its test on matches it had never seen; the current xg-v1.2 has not had its own test yet.",
    "model:pv": "Possession value (pv-v1) passed its test on matches it had never seen; v1.1 and v1.2 have not had their own test yet.",
    "model:sf_v3_a": V3_PREVIOUS_SAMPLE.format(name="System fit v3 H-A"),
    "model:sf_v3_b": V3_PREVIOUS_SAMPLE.format(name="System fit v3 H-B") .replace(
        "robustness checks are exploratory.", "a random-team placebo shows the effect is not specific to the new team."),
}


def final_wording(f: dict) -> None:
    if f.get("id") in FINAL_SCOUT:
        f["scout"] = FINAL_SCOUT[f["id"]]
    a = f.get("analyst")
    if isinstance(a, str) and "; summary {" in a:
        head, _, tail = a.partition("; summary ")
        try:
            f["analyst"] = f"{head}; summary: {_plain_summary(json.loads(tail.rstrip('.')))}."
        except ValueError:
            pass


GROUP_NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder",
              "W": "winger", "ST": "striker"}
GROUP_CODE = {"goalkeeper": "GK", "centre-back": "CB", "full-back": "FB", "central midfielder": "DM/CM", "attacking midfielder": "AM", "winger": "W",
              "striker": "ST"}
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


def sg1(x) -> str:
    """signed, one decimal, with a true minus sign: +1.2 / −0.4 / 0.0 (v4.2: numbers instead of a verdict word)."""
    s = n1(x)
    return s if s == "0.0" else (f"+{s}" if float(x) > 0 else f"−{s[1:]}")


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
            final_wording(f)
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
            self.cv_a2 = None
            a2 = cv / "amendment2"
            if (a2 / "club_value.parquet").exists():                    # v3.1: post-hoc amendment 2 (src/club_value_a2.py export)
                self.cv = pd.read_parquet(a2 / "club_value.parquet").set_index(["player_id", "team_id"]).sort_index()
                self.cv_a2 = json.loads((a2 / "value.json").read_text(encoding="utf-8"))
                self.cv_a2_cfg = json.loads((ROOT / "config" / "club_value_amendment2.json").read_text(encoding="utf-8"))["amendment"]
        pr = APP / "data" / "positions_v31"                                # v3.1: what matters for each position (src/position_relevance.py)
        self.rel = None
        if (pr / "relevance_final.json").exists():
            self.rel = json.loads((pr / "relevance_final.json").read_text(encoding="utf-8"))
            self.rel_cfg = json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))["rules"]
            self.risk31 = pd.read_parquet(pr / "risk_profile_v31.parquet").set_index(["season", "player_id", "team_id"]).sort_index()
            self.scout31 = pd.read_parquet(pr / "scout_summaries_v31.parquet").set_index(["season", "player_id", "team_id"]).sort_index()
            s42 = APP / "data" / "ovr_v2" / "scout_summaries_v42.parquet"   # v4.2: the same rule re-applied with OVR v2
            s43 = APP / "data" / "ovr_v43" / "scout_summaries_v43.parquet"  # v4.3: with the adopted OVR per group
            s5 = APP / "data" / "ovr_v3" / "scout_summaries_v5.parquet"     # v5: from the key measures, with OVR v3
            if s5.exists() or s43.exists() or s42.exists():
                self.scout31 = pd.read_parquet(s5 if s5.exists() else s43 if s43.exists() else s42).set_index(["season", "player_id", "team_id"]).sort_index()
            self.cards31 = pd.read_parquet(pr / "card_attributes_v31.parquet").set_index(["season", "player_id", "team_id"]).sort_index()
            self.units31 = pd.read_parquet(pr / "unit_metrics_v31.parquet").set_index(["season", "player_id", "team_id"]).sort_index()
            self.stories31 = json.loads((pr / "story_picks.json").read_text(encoding="utf-8"))
            self.rel_summary = json.loads((pr / "summary.json").read_text(encoding="utf-8"))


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


def market_flag(pid: int) -> dict | None:
    """derived flags (src/market_flags.py via bargains.json): 'left the Premier League' / 'source club mismatch – keep' / contract out of date"""
    M = market_data()
    for f in (M or {}).get("flags_table", []):
        if int(f["player_id"]) == int(pid):
            return {"flags": f["flags"], "excluded": bool(f["exclude_from_lists"]), "club_per_notes": f["club_per_notes"] or None,
                    "minutes_2026_27": f["minutes_2026_27_r1_10"]}
    return None


def no_minutes_text(fl: dict) -> str:
    """v3.3 (K5): replaces 'left the Premier League' (he may be injured)"""
    return f"No 2026-27 minutes — source lists him at {fl['club_per_notes']}" if fl.get("club_per_notes") else "No 2026-27 minutes"


def left_pl(pid: int) -> bool:
    f = market_flag(pid)
    return bool(f and f["excluded"])


def market(pid: int) -> dict:
    """Estimated value (FootballTransfers, with date), contract and estimated wage (Salary Sport, with date) for one player.
    v3.2: never 'market value' without its source; money in GBP millions to one decimal; no value -> 'Value not available', never 0."""
    M = market_data()
    e = (M or {}).get("players", {}).get(str(int(pid)))
    vdate = (M or {}).get("sources", {}).get("value_date", [None])
    vdate = vdate[-1] if vdate else None
    out = {"status": "missing", "scout": PRICE_MISSING, "gems_note": GEMS_NOTE, "value_text": PRICE_MISSING}
    if e and "market_value_gbp" in e:
        src = str(e.get("value_source") or "")
        lab = VALUE_LABEL if src.startswith("FootballTransfers") else f"Estimated value ({src or 'source not given'})"   # the row's own source
        v = f"{lab}: {money(e['market_value_gbp'])} ({e['value_date']})"
        if e.get("currency") == "EUR":
            v += f", converted from €{e['market_value'] / 1e6:.1f}m at {M['eur_to_gbp']} (rate of {M['rate_date']})"
        out = {"status": "entered", **e, "value_text": v, "gems_note": None}
    elif e:
        out.update({k: e[k] for k in ("contract_expiry", "contract_months", "expiring", "annual_wage_gbp", "wage_source") if k in e})
    parts = [out["value_text"]]
    if e and e.get("contract_expiry"):
        if e.get("contract_status") == "contract date out of date":
            out["contract_text"] = f"contract date out of date ({e['contract_expiry']}; treated as unknown)"
        else:
            out["contract_text"] = f"contract to {e['contract_expiry']}" + (f" ({e['contract_months']} months left{', expiring' if e.get('expiring') else ''})"
                                                                            if e.get("contract_months") is not None else "")
        parts.append(out["contract_text"])
    if e and e.get("annual_wage_gbp"):
        out["wage_text"] = f"{WAGE_LABEL}: about {money(e['annual_wage_gbp'])} a year ({e.get('value_date') or vdate})"
        parts.append(out["wage_text"])
    fl = market_flag(pid)
    if fl:
        out["flag"] = fl
        if fl["excluded"]:
            parts.append(f"{no_minutes_text(fl)} (not in the bargain or hidden-gem lists)")
    out["scout"] = "; ".join(parts) + "."
    return out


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


# ---------------------------------------------------------------------------------------------- v3.1: what matters for each position
_CAT = None
_LAB = None


def metric_name(m: str) -> str:
    """plain name of a metric: app plain language, else the positions catalogue label, else the relevance config's new-metric label."""
    global _CAT, _LAB
    if _LAB is None:                                                    # v3.3: the one label map (src/metric_labels_v33.py) comes first
        f = APP / "content" / "metric_labels.json"
        _LAB = json.loads(f.read_text(encoding="utf-8"))["metrics"] if f.exists() else {}
    if m in _LAB:
        return _LAB[m]["label"]
    V = v3()
    if m in V.metrics:
        return V.metrics[m].get("plain_name", m)
    if _CAT is None:
        _CAT = json.loads((ROOT / "data" / "positions_v2_1" / "catalogue.json").read_text(encoding="utf-8"))
    if m in _CAT["metrics"]:
        return _CAT["metrics"][m]["label"]
    if m in _CAT.get("model_based", {}):
        return _CAT["model_based"][m]
    nm = (V.rel_cfg or {}).get("new_metrics", {}).get(m) if V.rel is not None else None
    return nm["label"] if nm else m.replace("_", " ")


def rel_status(group: str, metric: str) -> str:
    """'used' | 'noisy' | 'not relevant' for a metric in a group (final matrix); 'used' when the matrix is not built."""
    V = v3()
    if V.rel is None or group not in V.rel["groups"]:
        return "used"
    G = V.rel["groups"][group]
    return "used" if metric in G["used"] else "noisy" if metric in G["noisy"] else "not relevant"


def risks31(season: str, pid: int, tid: int) -> list:
    V = v3()
    k = (season, int(pid), int(tid))
    if V.rel is None or k not in V.risk31.index:
        return []
    return json.loads(V.risk31.loc[k].risks)


def risk_beat(pid: int) -> dict:
    """'Watch out for': only the group's USED risk metrics (v3.1 final matrix), 2025-26 unit."""
    V = v3()
    x = V.pool[V.pool.player_id == pid].iloc[0]
    rk = risks31("2025-26", pid, int(x.team_id))
    cut = V.rel_cfg["apply"]["flag_from_pct"] if V.rel is not None else V.cfg["simulator"]["risk_flag_from_pct"]
    noun = GROUP_NOUN[x.group]
    if not rk:
        return {"id": "risk", "title": "Watch out for", "scout": f"No risk measure is reliable enough for a {noun} to flag anything.", "analyst": {}}
    r = rk[0]
    pct = int(r["percentile"])
    if r["percentile"] >= cut:
        scout = f"Watch out: {r['phrase']}. He is above {pct}% of {GROUP_PLURAL[x.group]} on this."
    else:
        scout = (f"No big risk flag: his highest risk measure is {metric_name(r['metric']).lower()}, where he is above {pct}% of {GROUP_PLURAL[x.group]} "
                 f"(our flag starts at {cut}%).")
    return {"id": "risk", "title": "Watch out for", "scout": scout, "metrics": [d["metric"] for d in rk],
            "analyst": {"measure": metric_name(r["metric"]), "value": r["value"], "percentile": r["percentile"], "flag_from_pct": cut,
                        "flagged": r["percentile"] >= cut, "risk_measures_for_position": [metric_name(d["metric"]) for d in rk]}}



CLUB_VALUE_COPY = ("Quality per game travels with a player; his value to a club depends on how much he'd play, who he'd replace, and how many points a "
                   "goal is worth to that club.")


def mins(x) -> str:
    return f"{int(round(float(x) / 10.0) * 10):,}"


def rate_word(xs: list, word: str) -> str:
    return f"who {word}s" if len(xs) == 1 else f"who {word}"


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
    mc = V.cv_a2["mover_check"] if V.cv_a2 else None
    a2, a1, rg, base = mc["amendment2"], mc["amendment1"], mc["registered"], mc["mae_baseline_same_share"]
    better = a2["difference_ci95"][1] < 0
    worse = a2["difference_ci95"][0] > 0
    word = ("more accurate than" if better else "less accurate than" if worse else "about as good as")
    return {"kept": M["kept"], "folds_hgb_better": M["folds_hgb_better"], "cv_mean": M["cv_mean"], "cv": M["cv"], "keep_rule": M["keep_rule"],
            "mover_check": {"n": mc["n"], "label": mc["label"], "mae_same_share": base, "amendment2": a2, "amendment1": a1, "registered": rg},
            "scout": (f"Minutes are a rough guide, not a validated prediction: on {mc['n']} past transfers our minutes rule was {word} assuming his "
                      f"minutes stay the same (checked after the rule was changed, on transfers we had already seen)."),
            "cv_line": (f"Minutes model: {M['kept']} kept (HistGradientBoosting beat it in {M['folds_hgb_better']} of 5 club-grouped folds; "
                        f"keep rule: all 5). Mean MAE {M['cv_mean']['mae_hgb']:.3f} vs {M['cv_mean']['mae_baseline']:.3f} (share of the group's minutes)."),
            "mover_line": (f"Mover check ({mc['label']}): MAE {a2['mae']:.3f} with amendment 2 vs {base:.3f} for 'same share as before', difference "
                           f"{a2['difference_vs_same_share']:+.3f} (95% interval {a2['difference_ci95'][0]:+.3f} to {a2['difference_ci95'][1]:+.3f}); "
                           f"amendment 1 {a1['mae']:.3f}, registered rule {rg['mae']:.3f}."),
            "amendment": "post-hoc amendment 2 (primary-group depth charts, rotation minutes, formation gaps)"}


def gap_beat(r: dict, title: str, bid: str) -> dict:
    return {"id": bid, "title": title, "scout": r["gap_text"], "label": "formation gap", "formation_gap": True,
            "analyst": {"slotted_as": r["group"], "squad_season": r["squad_season"], "version": "post-hoc amendment 2"}}


def minutes_beat(pid: int, club: int) -> dict:
    V = v3()
    r = cv_row(pid, club)
    team = dict(V.sim_clubs).get(club)
    title = "How much he'd play"
    if r is None:
        return {"id": "minutes", "title": title, "scout": "No minutes estimate for this club.", "analyst": {}}
    if r["formation_gap"]:
        return gap_beat(r, title, "minutes")
    noun = GROUP_NOUN[r["group"]]
    ms = minutes_summary()
    assume = f"Assumes he plays his usual position ({noun})."
    if r["is_current"]:
        so_far = f"; {mins(r['minutes_2026_27_so_far'])} so far in 2026-27 (rounds 1-10)" if r.get("minutes_2026_27_so_far") else ""
        full = f"{mins(r['minutes_full_season'])} minutes in {r['full_season']}" if r.get("minutes_full_season") else "no full season here yet"
        return {"id": "minutes", "title": title, "label": "current club", "caveat": None,
                "scout": f"Current club: {full}{so_far}.",
                "analyst": {"label": "current club", "minutes_full_season": r.get("minutes_full_season"), "full_season": r.get("full_season"),
                            "minutes_2026_27_so_far": r.get("minutes_2026_27_so_far"), "version": ms["amendment"]}}
    rng = f"likely between {mins(r['minutes_lo90'])} and {mins(r['minutes_hi90'])}"
    above = [t for t in r["takes"] if t.get("ranked_above")]
    below = [t for t in r["takes"] if not t.get("ranked_above")]
    who = []
    if below:
        who.append(f"from {names(below)}, {rate_word(below, 'rate')} lower")
    if above:
        who.append(f"in rotation with {names(above)}, {rate_word(above, 'rate')} higher")
    scout = f"{r['label'].capitalize()}: about {mins(r['minutes'])} minutes a season, {rng}." + (f" He would take minutes {' and '.join(who)}." if who else "")
    return {"id": "minutes", "title": title, "scout": f"{scout} {assume}", "label": r["label"], "caveat": ms["scout"],
            "analyst": {"slotted_as": r["group"], "label": r["label"], "minutes": r["minutes"], "minutes_lo90": r["minutes_lo90"],
                        "minutes_hi90": r["minutes_hi90"], "model_share": r["model_share"], "rank_in_group": r["rank"], "players_in_group": r["n_group"],
                        "club_slots": r["slots"], "available_minutes": r["available_minutes"], "squad_season": r["squad_season"],
                        "minutes_from_higher_ranked": r["from_above_minutes"], "takes": r["takes"], "depth_chart": r["depth"],
                        "cv": ms["cv_line"], "mover_check": ms["mover_line"], "rule": V.cv_a2_cfg["rule"]["taking"], "version": ms["amendment"]}}


def adds_beat(pid: int, club: int, par38: float | None = None) -> dict:
    V = v3()
    r = cv_row(pid, club)
    team = dict(V.sim_clubs).get(club)
    title = f"What he adds to {team}"
    if r is None:
        return {"id": "adds", "title": title, "scout": "No club value for this club.", "analyst": {}}
    if r["formation_gap"]:
        return {**gap_beat(r, title, "adds"), "verdict": "DESCRIPTIVE", "verdict_plain": verdict_word("DESCRIPTIVE"), "copy": CLUB_VALUE_COPY}
    pc = V.cv_ppg_club[club]
    pts, lo, hi = r["club_points"], r["club_points_lo90"], r["club_points_hi90"]
    if r["is_current"]:
        scout = f"This is his current club, so a move here adds nothing new; see his page for what he is worth to {team} now."
    elif lo > 0:
        scout = f"About {n1(pts)} extra league points a season for {team}, {likely(lo, hi)}."
    elif hi < 0:
        scout = f"He would cost {team} points: about {n1(-pts)} a season, {likely(-hi, -lo)}, because he would take minutes from better players."
    else:
        scout = f"For {team}: {sg1(pts)} points a season, likely between {sg1(lo)} and {sg1(hi)}."
    mk = market(pid)
    per10 = None
    if mk["status"] == "entered" and not r["is_current"]:
        per10 = pts / (mk["market_value_gbp"] / 1e7)
        scout += f" At {money(mk['market_value_gbp'])} that is about {n1(per10)} points a season for every £10m."
    return {"id": "adds", "title": title, "scout": scout, "club_value_per_10m": per10, "copy": CLUB_VALUE_COPY, "verdict": "DESCRIPTIVE", "verdict_plain": verdict_word("DESCRIPTIVE"),
            "label": "Description: model-derived, not yet validated as a forecast of points",
            "analyst": {"club_points": pts, "club_points_lo90": lo, "club_points_hi90": hi, "upgrade_goals": r["upgrade_goals"],
                        "club_points_per_goal": pc["ppg"], "club_points_per_goal_lo90": pc["ppg_lo90"], "club_points_per_goal_hi90": pc["ppg_hi90"],
                        "league_points_per_goal_b": V.cv_ppg["b"], "shrinkage_weight": pc["w"],
                        "forecast_p90": r["forecast_p90"], "takes": r["takes"], "vs_replacement_points_a_season": par38,
                        "formula": V.cv_cfg["step1_4_club_value"]["rule"], "version": "club value v1, post-hoc amendment 2"}}


def club_rankings(pid: int) -> dict:
    """best/worst clubs for a player (formation gaps and his current club excluded)."""
    V = v3()
    if V.cv is None or pid not in V.cv.index.get_level_values(0):
        return {}
    d = V.cv.loc[pid].reset_index()
    ok = d[~d.formation_gap & ~d.is_current].sort_values("club_points", ascending=False)
    gaps = d[d.formation_gap].team.tolist()
    return {"best": ok.head(3)[["team_id", "team", "club_points"]].to_dict("records"), "worst": ok.tail(3)[["team_id", "team", "club_points"]].to_dict("records"),
            "formation_gaps": gaps}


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
        sign, out = "unclear", f"would change by {sg1(-pts)} points, likely between {sg1(-hi)} and {sg1(-lo)}"
    short = {"replacement": f"fringe {GROUP_CODE.get(noun, noun)}", "average": f"average regular {GROUP_CODE.get(noun, noun)}"}.get(mode) or o.get("named", who)
    return {"mode": mode, "scout": f"If {who} played his {m:,} minutes, {d['team']} {out}.", "sign": sign,
            "analyst": {"points": pts, "lo90": lo, "hi90": hi, "minutes": d["minutes"], "who": who, "who_short": short}}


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
def current_club(pid: int) -> str | None:
    """his 2026-27 club (rounds 1-10, most minutes) or None"""
    S = srv.store().seasons
    x = S[(S.season == "2026-27") & (S.player_id == int(pid))]
    return None if not len(x) else str(x.sort_values("minutes", ascending=False).iloc[0].team)


def club_now(pid: int, fallback: str | None = None) -> dict:
    """v3.3 (K3): current club = his 2026-27 club (rounds 1-10, most minutes) if he has minutes, else the club in the market file, else fallback"""
    c = current_club(pid)
    if c:
        return {"club": c, "source": "2026-27 minutes (rounds 1-10)"}
    e = ((market_data() or {}).get("players") or {}).get(str(int(pid)))
    if e and e.get("club"):
        return {"club": e["club"], "source": "estimated-value source (no 2026-27 minutes)"}
    return {"club": fallback, "source": "2025-26 club"}


def big_six_now(pid: int, team: str | None = None) -> str | None:
    """the big-six club he has joined since 2025-26 (current club), or None"""
    c = club_now(pid, team)["club"]
    return c if c in v3().cfg["big_six"] and c != team else None


def gem_ok(pid: int, team: str | None = None) -> bool:
    return not left_pl(pid) and big_six_now(pid, team) is None


def wages_default() -> bool:
    return bool((market_data() or {}).get("include_wages_default", False))


def top_bargain(exclude=frozenset(), max_age: int = 30) -> dict | None:
    """v3.3: the top of the default ranking (points per GBP 10m of total cost, wages on) among ranked players aged 30 or under (not excluded:
    no 2026-27 minutes), or None before market values exist"""
    B = bargains(age_max=max_age)
    c = [r for r in B.get("rows", []) if r["player_id"] not in exclude and (r["pts_per_10m"] or 0) > 0]
    return c[0] if c else None


def story_cards() -> list:
    """Hub stories (v3.1): picks from data/positions/story_picks.json, chosen by the rules in config/position_relevance.json."""
    V = v3()
    S = V.cfg["season"]
    SP = V.stories31
    rr, cd, tr = SP["risk_reward"], SP["club_dependency"], SP["transfer_room"]
    cards = []
    if rr:
        noun = GROUP_PLURAL[rr["group"]]
        cards.append({"id": "turnovers", "title": f"Is {rr['player_name']} worth the turnovers?", "href": f"/player/{rr['player_id']}?season={S}",
                      "scout": (f"His lost balls cost more than those of {int(rr['turnover_cost_p90_pct'])}% of {noun} (the danger they hand the opponent, "
                                f"by where and how he loses the ball), but he adds more value than {int(rr['gains_p90_pct'])}% of them. Worth "
                                f"{n1(rr['PAR'])} points to {rr['team']} over a fringe {GROUP_NOUN[rr['group']]}, {likely(rr['PAR_lo'], rr['PAR_hi'])}."),
                      "analyst": {"player_id": rr["player_id"], "turnover_cost_p90": rr["turnover_cost_p90"], "turnover_cost_percentile": rr["turnover_cost_p90_pct"],
                                  "value_gained_p90": rr["gains_p90"], "value_gained_percentile": rr["gains_p90_pct"], "PAR": rr["PAR"], "PAR_lo": rr["PAR_lo"],
                                  "PAR_hi": rr["PAR_hi"], "candidates": rr["n_candidates"], "rule": rr["rule"]},
                      "metrics": ["turnover_cost_p90", "gains_p90"], "group": rr["group"]})
    d = departure(cd["mvp_player_id"], S, cd["team_id"])
    now = current_club(cd["mvp_player_id"])
    since = f" (he has since left {cd['team']})" if now and now != cd["team"] else ""
    cards.append({"id": "departure", "title": f"{S}: what if {cd['mvp']} left {cd['team']}?", "href": f"/club/{cd['team_id']}?season={S}",
                  "scout": (f"In {S} he carried {round(100 * cd['dependency'])}% of {cd['team']}'s squad value, the most of any club{since}. "
                            + d["sentences"][0]["scout"]),
                  "analyst": {"season": S, "share_of_positive_value": cd["dependency"], "mvp_points": cd["mvp_par"], "squad_positive_points": cd["par_positive_sum"],
                              "club_2026_27": now, "runner_up": f"{cd['runner_up']['team']} ({round(100 * cd['runner_up']['dependency'])}%)", "rule": cd["rule"]}})
    top = top_bargain(exclude={int(rr["player_id"])} if rr else set())
    if top is not None:                                                 # market values exist: the top of the default ranking, aged 30 or under
        cost = (f"estimated value {money(top['fee_gbp'])} + wages {money(top['wage_gbp'])} a year" if top["wage_gbp"] else
                f"estimated value {money(top['fee_gbp'])}; wage not available")
        cards.append({"id": "bargain", "title": "The best bargain (aged 30 or under)", "href": "/bargains?age_max=30",
                      "scout": (f"{top['player_name']} ({top['club_now']}, {int(top['age']) if top.get('age') else 'age unknown'}): about {top['pts_per_10m']:.1f} "
                                f"league points a season for every £10m of total cost ({cost}). {YOUNG_NOTE}"),
                      "analyst": {"player_id": top["player_id"], "par38": top["par38"], "fee_gbp": top["fee_gbp"], "wage_gbp": top["wage_gbp"],
                                  "total_gbp": top["total_gbp"], "pts_per_10m_total": top["pts_per_10m"], "tier": top["tier"],
                                  "rule": ("top of the default bargain ranking (forecast PAR per 38 per £10m of fee + 52 x weekly wage), aged 30 or under; "
                                           "excluding players with no 2026-27 minutes and the risk-vs-reward story's player")}})
    elif tr["kind"] == "hidden_gem":
        rng = f", {likely(tr['score_lo90'], tr['score_hi90'])}" if tr.get("score_lo90") is not None else ""
        cards.append({"id": "bargain", "title": "Find the next hidden gem", "href": "/transfer",
                      "scout": (f"{tr['player_name']} ({tr['team']}, {tr['age']}) tops our list: forecast to be worth {n1(tr['score_par38'])} points a "
                                f"season more than a fringe {GROUP_NOUN[tr['group']]}{rng}. {GEMS_NOTE}"),
                      "analyst": {"player_id": tr["player_id"], "score_par38": tr["score_par38"], "score_lo90": tr.get("score_lo90"), "score_hi90": tr.get("score_hi90"),
                                  "age": tr["age"], "rule": tr["rule"]}})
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
def risk_tag(r: dict, season: str | None = None) -> dict:
    """Transfer Room tags from the group's USED risk metrics (v3.1), from the list's own season."""
    V = v3()
    cut = V.rel_cfg["apply"]["flag_from_pct"] if V.rel is not None else V.cfg["simulator"]["risk_flag_from_pct"]
    rk = risks31(r.get("season") or season or "2025-26", r["player_id"], r["team_id"])
    tags = list(dict.fromkeys(d["tag"] for d in rk if d["percentile"] >= cut))
    return {"tags": tags or ["No big risk flag"], "flagged": bool(tags), "cut": cut, "metrics": [d["metric"] for d in rk if d["percentile"] >= cut]}


KEY_BLOCKS_RULE = ("Bars: the key measures for his position (config/key_measures_v1.json), each on the OVR scale: 75 + 8 x z against regular "
                   "players of his position (75 = average; between 55 and 97), with his value printed. Risk measures are flipped (higher bar = fewer).")


def key_blocks(season: str, pid: int, tid: int, g: str) -> list | None:
    """v5: one bar per key measure: 75 + 8 z (unshrunk, risk flipped), clamped 55-97, with the value printed."""
    import v33 as _v33
    D = _v33.v3data()
    k = (season, int(pid), int(tid))
    if D is None or k not in D["O"].index:
        return None
    o = D["O"].loc[k]
    out = []
    for i, m in enumerate(D["km"][g]):
        km, z, v = m["metric"], fnum(o.get(f"k{i}::z")), fnum(o.get(f"k{i}::value"))
        if z is not None and not math.isfinite(z):                       # SD 0 among regulars: z = 0 (config/ovr_v3.json)
            z = 0.0
        if km == "gk_goals_prevented_p90":
            raw = fnum(o.get("gp_pooled")) if pd.notna(o.get("gp_pooled")) else fnum(o.get("gp_raw_season"))
            vt = "no data" if raw is None else f"{raw:+.2f} (noisy)"
            if z is None and raw is not None:                           # shrunk to the average (reliability 0): counted as average
                z, vt = 0.0, f"{raw:+.2f} (noisy; counted as average)"
        else:
            vt = ("no data: left out" if D.get("amend") else "no data") if v is None else _v33.fmt(v, km)
        out.append({"block": _v33.label(km), "short": m["named"], "metric": km, "risk": m["role"] == "risk", "value": v, "value_text": vt,
                    "rating": None if z is None else int(min(97, max(55, math.floor(75 + 8 * z + 0.5)))), "key_measure": True})
    return out


def ovr_of(season: str, pid: int, tid: int) -> dict:
    """v5: OVR v3 (with its 90% range) for a list row."""
    R = srv.store_par().ratings.set_index(["season", "player_id", "team_id"])
    k = (season, int(pid), int(tid))
    if k not in R.index:
        return {"ovr": None, "ovr_lo90": None, "ovr_hi90": None}
    x = R.loc[k]
    return {"ovr": fnum(x.ovr), "ovr_lo90": fnum(x.ovr_lo90), "ovr_hi90": fnum(x.ovr_hi90)}


OVR_HOW = {"text": "How the overall rating is calculated", "href": "/models#m-positions"}


def transfer_rows(tr: dict, signed: list | None = None) -> list:
    out = []
    for r in tr["rows"]:
        if left_pl(r["player_id"]):                                     # no 2026-27 minutes -> not in the hidden-gem list
            continue
        b6 = big_six_now(r["player_id"], r["team"])                     # v3.3 (K3): eligibility by CURRENT club
        if b6:
            if signed is not None:
                signed.append({"player_id": r["player_id"], "player_name": r["player_name"], "team": r["team"], "club_now": b6, "age": r["age"],
                               "text": f"already signed by {b6}"})
            continue
        noun = GROUP_NOUN[r["group"]]
        cn = club_now(r["player_id"], r["team"])
        rng = f", {likely(r['score_lo90'], r['score_hi90'])}" if r["score_lo90"] is not None else ""
        mk = market(r["player_id"])
        out.append({**r, **ovr_of(r.get("season") or tr.get("season") or "2025-26", r["player_id"], r["team_id"]),
                    "initials": initials(r["player_name"]), "photo": photo_url(r["player_id"]), "noun": noun, "risk": risk_tag(r, tr.get("season")),
                    "market": mk, "price_note": mk["gems_note"], "club_now": cn["club"], "club_now_source": cn["source"],
                    "form_note": f"2025-26 form at {r['team']}" if cn["club"] != r["team"] else None,
                    "no_forecast": any("no M0 forecast" in f for f in (r["reliability_flags"] or [])),
                    "scout": f"Forecast to be worth {n1(r['score_par38'])} points a season more than a fringe {noun}{rng}."})
    return out


def age_ok(a, age_min: int | None, age_max: int | None) -> bool:
    if age_min is None and age_max is None:
        return True
    if a is None:
        return False
    return (age_min is None or a >= age_min) and (age_max is None or a <= age_max)


def transfer(season: str = "2025-26", age_min: int | None = None, age_max: int | None = None) -> dict:
    tr = srv.transfer_room(season)
    rc = tr["retro_check"]
    diff, ci = rc["difference"]["value"], rc["difference"]["ci95_newcombe"]
    if diff > 0 and ci[0] <= 0:
        banner, verdict = "Early sign: our 2024-25 list did better than other players, but not by enough to prove it.", "EXPLORATORY"
    elif diff > 0:
        banner, verdict = "Our 2024-25 list did better than other players, and the gap is larger than chance alone would give.", "SUCCESS"
    else:
        banner, verdict = "Our 2024-25 list did not do better than other players.", "FAILURE"
    signed = []
    rows_all = transfer_rows(tr, signed)
    rows = [r for r in rows_all if age_ok(r["age"], age_min, age_max)]
    return {**tr, "rows": rows, "n_all": len(rows_all), "age_min": age_min, "age_max": age_max, "signed": signed, "ovr_how": OVR_HOW,
            "showing": f"Showing {len(rows)} of {len(rows_all)} hidden gems", "title": GEMS, "list_note": GEMS_NOTE if any(r["price_note"] for r in rows) else None,
            "rule": relabel(tr["rule"]), "banner": banner, "banner_verdict": verdict, "banner_verdict_plain": verdict_word(verdict),
            "banner_analyst": {"diamonds": rc["diamonds"], "non_diamonds": rc["non_diamonds"], "difference": diff, "ci95": ci}}


CONTRACT_FILTERS = [("all", "All"), ("2027", "Expires 2027"), ("2028", "Expires 2028"), ("2029", "Expires 2029"), ("2030+", "Expires 2030 or later"),
                    ("12m", "Within 12 months")]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def contract_cell(e: dict) -> dict:
    """v5: 'Contract until' (month and year), 'out of date' or 'not available'; sort key = the expiry date (unknown last)."""
    exp = e.get("contract_expiry")
    if not exp:
        return {"contract_until": "not available", "contract_sort": None, "contract_year": None, "contract_months": None, "contract_known": False}
    y, mth = int(exp[:4]), int(exp[5:7])
    if e.get("contract_status") == "contract date out of date":
        return {"contract_until": "out of date", "contract_sort": None, "contract_year": None, "contract_months": None, "contract_known": False}
    return {"contract_until": f"{MONTHS[mth - 1]} {y}", "contract_sort": exp, "contract_year": y, "contract_months": e.get("contract_months"),
            "contract_known": True}


def contract_ok(c: dict, f: str | None) -> bool:
    if f in (None, "", "all"):
        return True
    if not c["contract_known"]:
        return False
    if f == "12m":
        return c["contract_months"] is not None and c["contract_months"] <= 12
    if f == "2030+":
        return c["contract_year"] >= 2030
    return str(c["contract_year"]) == f


def bargains(age_min: int | None = None, age_max: int | None = None, wages: bool | None = None, contract: str | None = None) -> dict:
    """Bargains (value for money): 'Waiting for market values' until src/bargains.py has run; then a ranked table (DESCRIPTIVE).
    v3.3: total cost = fee + 52 x weekly wage (user setting, default on; wages=False -> fee only), current club, age filter, coverage line."""
    M = market_data()
    rules = json.loads((ROOT / "config" / "bargains.json").read_text(encoding="utf-8"))
    tmpl = ROOT / "data" / "market" / "market_values_template.csv"
    base = {"title": "Bargains (value for money)", "verdict": "DESCRIPTIVE", "verdict_plain": verdict_word("DESCRIPTIVE"),
            "label": "Description: value for money from our forecast, estimated values (FootballTransfers) and estimated wages (Salary Sport); not validated.",
            "rules": rules["rules"]["tiers"], "settings_sha256": rules["settings_sha256"]}
    if M is None:
        return {**base, "status": "waiting", "message": "Waiting for market values",
                "detail": ("Market values, contracts and wages are entered by hand: fill data/market/market_values_template.csv, save it as "
                           "data/market/market_values.csv, check it with python src/market_check.py check FILE, set the EUR to GBP rate in "
                           "config/bargains.json and run python src/bargains.py."),
                "template_rows": max(0, sum(1 for _ in open(tmpl, encoding="utf-8-sig")) - 1) if tmpl.exists() else 0, "rows": []}
    inc = wages_default() if wages is None else bool(wages)
    if inc and "value_for_money_total" not in next(iter(M["players"].values()), {}) and not any("value_for_money_total" in e for e in M["players"].values()):
        inc = False                                                     # an older bargains.json (no total cost yet)
    V = v3()
    pool = V.pool.set_index("player_id")
    ranked = []
    for pid, e in M["players"].items():
        pid = int(pid)
        if "market_value_gbp" not in e or pid not in pool.index or e.get("excluded") or "value_for_money" not in e:
            continue
        x = pool.loc[pid]
        mk = market(pid)
        cn = club_now(pid, x.team)
        vfm = e.get("value_for_money_total") if inc else e.get("value_for_money")
        tier = e.get("tier_total") if inc else e.get("tier")
        wage = e.get("annual_wage_gbp")
        total = e["market_value_gbp"] + (wage or 0.0)
        age = fnum(x.age)
        ranked.append({**ovr_of("2025-26", pid, int(x.team_id)), **contract_cell(e),
                       "player_id": pid, "player_name": x.player_name, "team": x.team, "team_id": int(x.team_id), "group": x.group, "age": age,
                       "initials": initials(x.player_name), "photo": photo_url(pid), "tier": tier, "par38": e.get("par38"),
                       "fee_gbp": e["market_value_gbp"], "wage_gbp": wage, "total_gbp": total if inc else e["market_value_gbp"], "wage_missing": not wage,
                       "pts_per_10m": vfm, "value_for_money": e.get("value_for_money"), "value_for_money_total": e.get("value_for_money_total"),
                       "market": mk, "club_now": cn["club"], "club_now_source": cn["source"],
                       "form_note": f"2025-26 form at {x.team}" if cn["club"] != x.team else None,
                       "scout": (f"About {vfm:.1f} league points a season for every £10m of {'total cost (fee + wages)' if inc else 'estimated value (fee only)'}."
                                 if vfm is not None else "No forecast.")})
    ranked.sort(key=lambda r: -(r["pts_per_10m"] if r["pts_per_10m"] is not None else -1e9))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    contract = contract if contract in dict(CONTRACT_FILTERS) else "all"
    rows = [r for r in ranked if age_ok(r["age"], age_min, age_max) and contract_ok(r, contract)]
    no_value = [int(p) for p in pool.index if "market_value_gbp" not in M["players"].get(str(int(p)), {})]
    left = [f for f in M.get("flags_table", []) if f["exclude_from_lists"]]
    return {**base, "status": "ready", "rows": rows, "n_ranked": len(ranked), "n_shown": len(rows), "age_min": age_min, "age_max": age_max,
            "include_wages": inc, "include_wages_default": wages_default(), "ovr_how": OVR_HOW,
            "contract": contract, "contract_filters": [{"value": v, "label": l} for v, l in CONTRACT_FILTERS],
            "contract_note": "Contract dates as entered with the estimated values; 'Within 12 months' counts from the value date.",
            "showing": f"Showing {len(rows)} of {len(ranked)} ranked players",
            "coverage": f"Ranked among {len(ranked)} players with an estimated value ({len(no_value)} players in the forecast pool have none).",
            "basis": ("Points per £10m of total cost: estimated value + 52 x weekly wage (Salary Sport, gross). A missing wage ranks on the fee alone."
                      if inc else "Points per £10m of estimated value (fee only; the registered rule)."),
            "cost_rule_label": ("User setting (App v3.3, 2026-12-07, at the author's request): ranks by total cost (fee + wages) instead of the "
                                "registered fee-only rule; the registered fee-only figures are shown with wages off. Not part of the registered settings."
                                if M.get("total_cost_label") else None),
            "tiers": M["tiers_total"] if inc and M.get("tiers_total") else M["tiers"], "quartiles": M["quartiles_total"] if inc and M.get("quartiles_total") else M["quartiles"],
            "eur_to_gbp": M["eur_to_gbp"], "rate_date": M["rate_date"], "n_with_value": M["n_with_value"], "young_note": YOUNG_NOTE,
            "sources": {"value": f"{VALUE_LABEL}, {', '.join(M['sources']['value_date'])}", "wage": f"{WAGE_LABEL}, {', '.join(M['sources']['value_date'])}"},
            "n_no_value": len(no_value), "n_pool": int(len(pool)), "n_left_pl": len(left),
            "left_pl": [{"player_id": int(f["player_id"]), "name": f["player_name"], "club": f["club_in_our_data"], "now": f["club_per_notes"],
                         "text": no_minutes_text({"club_per_notes": f["club_per_notes"]})} for f in left]}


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
                     "blocks": []})                                     # v3.4 (L1): the v2 area ratings are retired
        import ovr_v2_read as _o2r                                      # v5 amendment 1: coverage / no rating
        card["coverage"] = _o2r.coverage_text(x.get("n_key"), x.get("n_key_total"))
        if pd.isna(x.ovr):
            card["ovr_scout"] = card["no_rating"] = _o2r.NO_RATING + (f" ({card['coverage']})" if card["coverage"] else "")
    if len(sc):
        card["summary"] = sc.iloc[0].scout
        card["summary_template"] = sc.iloc[0].template
        card["summary_analyst"] = {k: v for k, v in json.loads(sc.iloc[0].analyst).items() if "area" not in k and "block" not in k}
    V = v3()
    k31 = (season, pid, tid)
    if V.rel is not None and k31 in V.scout31.index:                  # v3.1 summary: only the group's used metrics
        x31 = V.scout31.loc[k31]
        card["summary"], card["summary_template"] = x31.scout, x31.template
        a31 = json.loads(x31.analyst)
        card["summary_analyst"] = {"overall": a31["ovr"], "top_risk": metric_name(a31["top_risk_flag"]) if a31["top_risk_flag"] else "none",
                                   "top_risk_percentile": a31["top_risk_pct"], "rules": a31["rules"]}
        card["summary_metrics"] = json.loads(x31.metrics)
    import v33 as _v33
    pool_n = int(len(_v33.pool(season, g)))
    small = _v33.small_pool(pool_n)
    kb = key_blocks(season, pid, tid, g)
    if kb is not None:                                                  # v5: the card bars are the key measures on the 75 scale
        card["blocks"] = kb
        card["attributes_rule"] = KEY_BLOCKS_RULE
    elif small:                                                          # v3.4 (L2): too few peers this season -> no bars or ranks on the card
        card["small_pool_text"] = _v33.small_pool_text(g, pool_n)
        card["summary"] = card["small_pool_text"] + "."
        card.pop("summary_analyst", None)
    elif V.rel is not None and k31 in V.cards31.index:                 # v3.1 card attributes: the group's top 4 used strengths
        card["blocks"] = [{"block": metric_name(a["metric"]), "rating": a["percentile"], "metric": a["metric"]}
                          for a in json.loads(V.cards31.loc[k31].attributes) if a["percentile"] is not None]
        card["attributes_rule"] = V.rel_cfg["apply"]["card_attributes"]
    out["card"] = card
    fl = market_flag(pid)                                              # v3.2: e.g. 'left the Premier League' (card and PAR kept)
    if fl:
        out["status_flag"] = {"text": "No 2026-27 minutes" if fl["excluded"] else fl["flags"].capitalize(),
                              "detail": (f"{no_minutes_text(fl)} (rounds 1-10; this could be injury). Not in the bargain or hidden-gem lists."
                                         if fl["excluded"] else fl["flags"]),
                              "excluded": fl["excluded"]}
    out["par"] = item("PAR", r.PAR, f"Worth {n1(r.PAR)} points to {r.team} over a fringe {noun} in his {int(round(r.minutes)):,} minutes, "
                                    f"{likely(r.PAR_lo, r.PAR_hi)}.",
                      {"PAR": float(r.PAR), "PAR_lo": float(r.PAR_lo), "PAR_hi": float(r.PAR_hi), "PAA": float(r.PAA), "PAR_per38": float(r.PAR_per38),
                       "value_p90": float(r.value_p90), "replacement_p90": float(r.replacement_p90), "version": "PAR v2"},
                      lo=r.PAR_lo, hi=r.PAR_hi)
    secs = out["sections"]
    # risk vs reward
    if g != "GK" and len(rt) and pd.notna(rt.iloc[0].gains_p90) and rel_status(g, "gains_p90") == "used" and rel_status(g, "losses_size_p90") == "used":
        secs.append({"id": "risk_reward", "title": "Risk vs reward", "items": [risk_reward(rt.iloc[0], g)]})
    # risks for his position (v3.1: only the group's used risk metrics); the raw turnover count is Analyst-only context
    rk = risks31(season, pid, tid)
    if rk and not small:                                               # v3.4 (L2): no percentile risk flags from a small pool
        cut = v3().rel_cfg["apply"]["flag_from_pct"]
        def risk_say(d):
            if d["percentile"] >= cut:                                  # flagged: the risk phrase
                return f"{d['phrase'][0].upper() + d['phrase'][1:]}: higher than {int(d['percentile'])}% of {GROUP_PLURAL[g]} (flagged)."
            return f"Higher than {int(d['percentile'])}% of {GROUP_PLURAL[g]}: not a concern (flag from {cut}%)."
        its = [item(d["metric"], d["value"], risk_say(d), {"percentile": d["percentile"], "flag_from_percentile": cut},
                    metric=d["metric"], percentile=d["percentile"]) for d in rk]
        for i_ in its:
            i_["plain_name"] = metric_name(i_["key"])
            rr = v3().rel["groups"][g]["used"].get(i_["key"], {}).get("reliability")
            if rr is not None:
                i_["reliability"] = rr
        if view == "analyst" and len(rt) and rel_status(g, "turnovers_p90") == "used" and pd.notna(rt.iloc[0].turnovers_p90):
            ctx = item("turnovers_p90", rt.iloc[0].turnovers_p90, None, {"percentile": fnum(rt.iloc[0].turnovers_p90_pct)})
            ctx["plain_name"], ctx["flag"] = "Turnovers per 90 (raw count, context only)", "context: depends on how much and where he has the ball"
            its.append(ctx)
        note = "Only the risk measures that matter for his position and pass the reliability check."
        if any(d["metric"].startswith("turnover_cost") for d in rk):
            note += (" Turnover cost = the danger his lost balls hand the opponent (expected non-penalty xG conceded), by where on the pitch he "
                     "gives the ball away and how.")
        secs.append({"id": "risks", "title": f"Risks for a {noun}", "note": note, "items": its})
    # attacks he ends (promising attacks ended)
    X = srv.store_v2x()
    if X is not None and g != "GK":
        pr = X.prom[(X.prom.player_id == pid) & (X.prom.season == season)]
        rel = X.psum["reliability"]
        if len(pr):
            p = pr.iloc[0]
            its = [item("ended_p90", p.ended_p90, f"{n2(p.ended_p90)} attacks per 90 that reached a dangerous area ended with his lost ball or failed "
                                                  f"action" + ("." if small else f" (more than {int(p.ended_p90_pct)}% of regulars)."),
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
    # v3.1: apply the final matrix (not relevant: never shown; noisy: Analyst only, badged; used: shown)
    alias = {"ended_p90": "promising_ended_p90", "above_p90": "promising_above_exp_p90", "npxg_per_shot": "xg_per_shot", "goals_minus_npxg": "goals_minus_xg_p90",
             "risk_ratio": "gains_p90"}
    for s_ in secs:
        keep = []
        for i in s_["items"]:
            m = alias.get(i["key"], i["key"])
            st = rel_status(g, m) if not m.startswith("above_") else "used"
            if st == "not relevant":
                continue
            i["metric"] = m
            if st == "noisy":
                i["noisy"], i["scout_hidden"] = True, True
            keep.append(i)
        s_["items"] = keep
    secs[:] = [s_ for s_ in secs if s_["items"]]
    if small:                                                           # v3.4 (L2): values only, no percentiles from a pool under 20
        for s_ in secs:
            for i in s_["items"]:
                i["analyst"] = {k: v for k, v in (i.get("analyst") or {}).items() if "pct" not in k and "percentile" not in k}
                i.pop("percentile", None)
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

    # v3.1 final matrix: not relevant -> dropped; noisy -> 'more metrics' with a noisy badge (never a strength or flag); used -> unchanged
    g = P.get("group")
    noisy = []
    for b in P["blocks"]:
        kept = []
        for i in b["items"]:
            st = rel_status(g, i["metric"])
            if st == "not relevant":
                continue
            if st == "noisy":
                i["noisy"] = True
                noisy.append(i)
                continue
            kept.append(i)
        b["items"] = kept
    P["shown_separately"] = [i for i in P["shown_separately"] if rel_status(g, i["metric"]) != "not relevant"]
    more = [i for i in P["more"] if rel_status(g, i["metric"]) != "not relevant"] + noisy
    for i in more:
        if rel_status(g, i["metric"]) == "noisy":
            i["noisy"] = True
    P["more"] = more
    for b in P["blocks"]:
        b["items"] = [i for i in b["items"] if keep(i)]
    P["blocks"] = [b for b in P["blocks"] if b["items"]]
    P["shown_separately"] = [i for i in P["shown_separately"] if keep(i)]
    P["more"] = [i for i in P["more"] if keep(i)]
    P["view"] = view
    P["relevance_note"] = "Measures that matter for his position; 'noisy' measures are too unreliable over one season to judge him on."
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
    CV0 = V.cv.reset_index() if V.cv is not None else None                # formation gaps (amendment 2): never suggested as a need
    gaps0 = set(CV0[(CV0.team_id == team_id) & CV0.formation_gap].group) if CV0 is not None and "formation_gap" in CV0 else set()
    weak = pos[pos.ranked & ~pos.group.isin(gaps0)].sort_values("points_per38").head(3)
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
    D = D[[gem_ok(int(p), t) for p, t in zip(D.player_id, D.team)]]
    strengthen = []
    CV = V.cv.reset_index() if V.cv is not None else None
    in_cv = CV is not None and (CV.team_id == team_id).any()

    def cvv(pid):
        r = cv_row(int(pid), team_id) if in_cv else None
        if r is not None and r.get("formation_gap"):
            return None
        return None if r is None else {"club_points": r["club_points"], "club_points_lo90": r["club_points_lo90"], "club_points_hi90": r["club_points_hi90"],
                                       "minutes": r["minutes"], "label": r["label"]}

    gap_groups = set(CV[(CV.team_id == team_id) & CV.formation_gap].group) if in_cv and "formation_gap" in CV else set()
    for w in weak.itertuples():
        if w.group in gap_groups:                                       # formation gap: not a place this club plays; no suggestions
            continue
        m = D[D.group == w.group].sort_values("score_par38", ascending=False)
        m = m[[cvv(x) is not None or not in_cv for x in m.player_id]].head(2)
        best = []
        if in_cv:
            b = CV[(CV.team_id == team_id) & (CV.group == w.group) & ~CV.is_current & ~CV.formation_gap].sort_values("club_points", ascending=False).head(3)
            names_ = V.pool.set_index("player_id")
            best = [{"player_id": int(x.player_id), "name": names_.player_name.get(x.player_id), "team": names_.team.get(x.player_id),
                     "initials": initials(names_.player_name.get(x.player_id)), "club_points": float(x.club_points), "club_points_lo90": float(x.club_points_lo90),
                     "club_points_hi90": float(x.club_points_hi90), "minutes": float(x.minutes), "label": x.label} for x in b.itertuples()]
        L64 = v64_lists(team_id, w.group)                               # v6.4: lists within the club's spending band (app/v64.py)
        strengthen.append({"group": w.group, "noun": GROUP_NOUN[w.group], "points_per38": float(w.points_per38),
                           "scout": f"{GROUP_PLURAL[w.group].capitalize()}: {n1(abs(w.points_per38))} points a season "
                                    f"{'below' if w.points_per38 < 0 else 'above'} a league-average group.",
                           "best_value": best, "bargains": club_bargains(team_id, w.group, cvv),
                           "diamonds": [{"player_id": int(x.player_id), "name": x.player_name, "team": x.team, "age": int(x.age),
                                         "score_par38": float(x.score_par38), "initials": initials(x.player_name), "club_value": cvv(x.player_id),
                                         "price_note": market(x.player_id)["gems_note"]}
                                        for x in m.itertuples()]})
        if L64 is not None:
            strengthen[-1].update(L64)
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
            "xi": xi, "formation": V.cfg["club_xi"]["formation"], "mvp": cp, "strengthen": strengthen, "rest_defence": rest, "budget": v64_budget(team_id),
            "club_value": {"available": bool(in_cv), "squad_season": "2026-27", "copy": CLUB_VALUE_COPY, "verdict_plain": verdict_word("DESCRIPTIVE"),
                           "ppg": V.cv_ppg_club.get(team_id) if V.cv is not None else None,
                           "note": "Club value uses the current squad (2026-27, rounds 1-10) whatever season is shown above."},
            "analyst": {"archetype": c.archetype, "axes": {f"axis{i}": {"z": fnum(c[f"axis{i}_z"]), "phrase": c[f"axis{i}_phrase"]} for i in range(1, 6)},
                        "axis_names": S0.teams_j["axis_names"], "par_sum": cp.get("par_sum"), "positions": rec(pos)}}


def v64_lists(team_id: int, group: str) -> dict | None:
    """v6.4: the three lists computed within the club's spending band; for a club outside the 2026-27 league, empty lists (see v64_budget)"""
    try:
        import v64
    except Exception:                                                  # noqa: BLE001
        return None
    if v64.data() is None:
        return None
    L = v64.dashboard_lists(team_id, group)
    return L if L is not None else {"bargains": [], "diamonds": [], "best_value": []}


def v64_budget(team_id: int) -> dict | None:
    try:
        import v64
    except Exception:                                                  # noqa: BLE001
        return None
    if v64.data() is None:
        return None
    c = v64.club_data(team_id)
    if c is None:
        team = (v3().clubs.get(int(team_id)) or {}).get("team", "This club")
        return {"available": False, "sentence": v64.SENTENCE, "empty": v64.EMPTY,
                "note": f"Not available: {team} is not in the 2026-27 Premier League, so it has no current squad or spending band."}
    return {"available": True, "sentence": v64.SENTENCE, "empty": v64.EMPTY, "shortlist_href": f"/club/{int(team_id)}/shortlist",
            "band_text": v64.band_block(c, "scout")["text"]}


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
        inc = wages_default() and "tier_total" in e                     # v3.3: total cost (fee + 52 x weekly wage) by default
        if (e.get("tier_total") if inc else e.get("tier")) != "Bargain" or e.get("excluded") or pid not in pool.index or pool.loc[pid].group != group                 or int(pool.loc[pid].team_id) == team_id:
            continue
        c = cvv(pid)
        cost = e["market_value_gbp"] + ((e.get("annual_wage_gbp") or 0.0) if inc else 0.0)
        team0 = pool.loc[pid].team
        now = club_now(pid, team0)["club"]
        if now == V.clubs.get(team_id, {}).get("team"):
            continue
        out.append({"player_id": pid, "name": pool.loc[pid].player_name, "team": now, "form_note": f"2025-26 form at {team0}" if now != team0 else None,
                    "initials": initials(pool.loc[pid].player_name),
                    "market_value_gbp": e["market_value_gbp"], "value_text": f"{VALUE_LABEL}: {money(e['market_value_gbp'])} ({e['value_date']})"
                    + (f"; total cost with wages {money(cost)}" if inc and e.get("annual_wage_gbp") else ""),
                    "value_source": e["value_source"], "value_date": e["value_date"], "club_value": c, "total_cost_gbp": cost,
                    "club_value_per_10m": (c["club_points"] / (cost / 1e7)) if c else None, "plain": e.get("plain")})
    out.sort(key=lambda x: -(x["club_value_per_10m"] if x["club_value_per_10m"] is not None else -1e9))
    return out[:3]


def rec(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


# ---------------------------------------------------------------------------------------------- results, search, meta
UNPROVEN = ("not proven", "failed", "failure", "not testable", "couldn't test", "could not", "exploratory", "early sign", "pending", "depends on method",
            "already used", "still to come", "not specific", "awaits", "no detectable", "not significantly", "did not")


def proven(f: dict) -> bool:
    """v4.2: a finding is shown on /results only if it passed its test (SUCCESS) and nothing in its text says otherwise
    (e.g. 'on a sample we had already used', 'the fresh-data test is still to come', 'exploratory')."""
    if f.get("verdict") not in ("SUCCESS", "ROBUST"):
        return False
    text = " ".join(str(f.get(k) or "") for k in ("title", "scout", "why", "analyst", "verdict_plain")).lower()
    return not any(w in text for w in UNPROVEN)


def robust_finding() -> dict | None:
    """v4.1 robust-only rule: game-state effects that both methods agree on (app/data/v4, labelled post-hoc)."""
    try:
        import v4
        G = v4.robust_block()
    except Exception:                                                  # noqa: BLE001
        return None
    if not G or not G["findings"]:
        return None
    keep = {("shots_p90", "leading"), ("npxg_for_p90", "leading"), ("npxg_per_shot", "leading"), ("possession_share", "trailing")}
    lines = [x["text"] for x in G["findings"] if (x["metric"], x["state"]) in keep]
    return {"id": "game_state_robust", "verdict": "ROBUST", "verdict_plain": "Robust", "title": "What changes with the score",
            "scout": " ".join(lines) or G["findings"][0]["text"],
            "why": "Read a team's numbers against its game state: a side that leads often shoots less by choice.",
            "analyst": (f"{G['counts'].get('robust', 0)} of {sum(G['counts'].values())} game-state effects are robust: a within-team regression and a "
                        "simple same-team, same-minute comparison agree in sign and both 90% ranges exclude zero (rule added after the v4 results)."),
            "source": "data/teams_v4_1/v41.json (src/game_state_v41.py)", "registration": None}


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
    out = [f for f in out if proven(f)]                               # v4.2: /results shows proven or robust findings only
    out = [{**f, "analyst": re.sub(r"\baxis(\d)\b", r"axis \1", str(f.get("analyst") or ""))} for f in out]   # no raw keys on the page
    rb = robust_finding()
    if rb:
        out.append(rb)
    links = [{"href": "/report", "label": "Technical report (methods, every result, provenance of every number)"},
             {"href": "/cards", "label": "Game cards: every player with a 900-minute season"},
             {"href": "/findings", "label": "Findings charts"}, {"href": "/teams", "label": "Teams: style over the season"},
             {"href": "/matches", "label": "Matches: actions and possession replays"}, {"href": "/movers", "label": "Movers: players who changed club"},
             {"href": "/models-v1", "label": "Model tests (v1): validation and model cards"}, {"href": "/value", "label": "Value to the club (PAR tables)"},
             {"href": "/players", "label": "Player position panels (v2 page)"}, {"href": "/scouting", "label": "At another club (v2 page)"},
             {"href": "/compare", "label": "Compare (v2 page)"}]
    return {"findings": out, "pending": M["pending"], "confirmatory_scored": M["confirmatory_scored"], "links": links, "locked_href": "/report#ch-11",
            "report_line": "Tests that failed or are still pending are described in the Technical Report.", "report_href": "/report",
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
    c["ovr_scout"] = (f"Overall {int(c['ovr'])}, likely between {int(c['ovr_lo90'])} and {int(c['ovr_hi90'])}." if c["ovr"] is not None
                      else c.get("no_rating") or "Not enough data for an overall rating.")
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
    dia = dia[[gem_ok(int(p), t) for p, t in zip(dia.player_id, dia.team)]]
    d0 = dia.iloc[0]
    # story 1: risk vs reward (v3.1 rule: config/position_relevance.json stories.risk_reward)
    rrc = story_cards()[0]
    s1 = {"id": "risk", "tab": "Risk vs reward", "title": rrc["title"], "scout": rrc["scout"], "analyst": rrc["analyst"], "href": rrc["href"]}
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
          "href": "/results"}
    # story 3: the top diamonds, with the retro check's status
    tr = transfer("2025-26")
    names = [f"{r.player_name} ({club_now(int(r.player_id), r.team)['club']}, {int(r.age)})" for r in dia.head(3).itertuples()]
    s3 = {"id": "diamonds", "tab": "Hidden gems", "title": "Where the hidden gems are",
          "scout": (f"Our top three hidden gems (by performance) outside the big six: {', '.join(names)}. Last season's list did better than other players: "
                    f"{tr['banner_verdict_plain'].lower()}, {'not proven' if tr['banner_verdict'] == 'EXPLORATORY' else 'proven' if tr['banner_verdict'] == 'SUCCESS' else 'it did not'}." + (f" {GEMS_NOTE}" if any(market(int(r.player_id))["gems_note"] for r in dia.head(3).itertuples()) else "")),
          "analyst": {"top3": [{"player_id": int(r.player_id), "name": r.player_name, "score_par38": float(r.score_par38)} for r in dia.head(3).itertuples()],
                      "retro": tr["banner_analyst"], "banner_verdict": tr["banner_verdict"]}, "href": "/transfer"}
    tries = []
    for kind, name in TRY:
        if kind == "player":
            pid = next((p for p, n in srv.store().player_name.items() if n == name), None)
            tries.append({"label": name, "href": f"/player/{pid}"})
        else:
            tid = next(t["team_id"] for t in srv.store().teams_j["teams"] if t["team"] == name)
            tries.append({"label": name, "href": f"/club/{tid}", "team_id": tid})
    return {"season": S, "hero": {"top_player": int(top.player_id), "top_diamond": int(d0.player_id), "season": S},
            "stories": [s1, s2, s3], "try": tries, "verdicts": [verdict_word(v) for v in ("SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY")],
            "verdict_keys": ["SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY"]}


# ---------------------------------------------------------------------------------------------- v3.1: Model Results and About
GROUP_ORDER = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]


def relevance_matrix() -> dict:
    """the final 'what matters' matrix for the Model Results card: per group, used / noisy counts and the used metrics by role."""
    V = v3()
    if V.rel is None:
        return {}
    out = {"rule": V.rel["rule"], "groups": []}
    for g in GROUP_ORDER:
        G = V.rel["groups"][g]
        rl = lambda d: None if d.get("reliability") is None else round(d["reliability"], 2)  # noqa: E731
        used = [{"metric": m, "name": metric_name(m), "role": d["role"], "reliability": rl(d)} for m, d in G["used"].items()]
        noisy = [{"metric": m, "name": metric_name(m), "role": d.get("role"), "reliability": rl(d)} for m, d in G["noisy"].items()]
        out["groups"].append({"group": g, "used": used, "noisy": noisy, "n_used": len(used), "n_noisy": len(noisy),
                              "n_not_relevant": len(G.get("not_relevant", {}))})
    return out


def model_results() -> dict:
    """v3.2 Model Results: summary table + technical cards (src/model_results_v32.py); every number read from a saved file."""
    p = APP / "content" / "model_results_v32.json"
    if not p.exists():
        return {"cards": [], "glossary": [], "missing": "python src/model_results_v32.py"}
    D = json.loads(p.read_text(encoding="utf-8"))
    try:                                                                # v6.4: spending bands and the Signing Score on the club value card
        import v64
        mb = v64.models_block()
        if mb:
            for c in D["cards"]:
                if c["id"] == "club_value":
                    c["budget"] = mb
            D["glossary"] = D["glossary"] + v64.GLOSSARY
    except Exception:                                                  # noqa: BLE001
        pass
    return {"cards": D["cards"], "columns": D["columns"], "how_we_test": D["how_we_test"], "limitations": D["limitations"],
            "glossary": D["glossary"], "matrix": relevance_matrix(), "note": D["note"], "n_numbers": len(D["provenance"]),
            "source_file": "app/content/model_results_v32.json"}


def _git(*args) -> str:
    import subprocess
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def about() -> dict:
    """About page facts read from the data and the repository (no network)."""
    M = pd.read_parquet(APP / "data" / "matches.parquet", columns=["season"])
    by = M.groupby("season").size()
    meta = json.loads((APP / "data" / "meta.json").read_text(encoding="utf-8"))
    mk = market_data()
    vd = ", ".join((mk or {}).get("sources", {}).get("value_date", [])) or None
    out = {"n_matches": int(len(M)), "by_season": {k: int(v) for k, v in by.items()}, "data_limit": meta["data_limit"],
           "data_version": meta["data_version"], "commit": _git("log", "-1", "--format=%h") or None, "updated": _git("log", "-1", "--format=%cs") or None,
           "value_date": vd, "rate": None if mk is None else {"eur_to_gbp": mk["eur_to_gbp"], "rate_date": mk["rate_date"]}}
    placeholders = {"commit": "[VERSION]", "updated": "[LAST UPDATED]", "value_date": "[VALUE DATE]", "data_version": "[DATA VERSION]"}
    out["missing"] = [k for k in placeholders if not out.get(k)]           # v3.2 (A5): never None on the page; shown as a placeholder instead
    for k, ph in placeholders.items():
        if not out.get(k):
            out[k] = ph
    return out


# ---------------------------------------------------------------------------------------------- routes
def register(app, server_module):
    global srv
    srv = server_module
    js = server_module.js

    @app.get("/v3/models")
    def _models31():
        return js(model_results())

    @app.get("/v3/about")
    def _about():
        return js(about())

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
    def _transfer(season: str = "2025-26", age_min: int | None = None, age_max: int | None = None):
        return js(transfer(season, age_min, age_max))

    @app.get("/v3/cards")
    def _cards(team_id: int | None = None):
        return js(cards(team_id))

    @app.get("/v3/card/{pid}")
    def _card(pid: int):
        return js(card_view(pid))

    @app.get("/v3/bargains")
    def _bargains(age_min: int | None = None, age_max: int | None = None, wages: int | None = None, contract: str | None = None):
        return js(bargains(age_min, age_max, None if wages is None else bool(wages), contract))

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
