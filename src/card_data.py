"""Game-card data for every player with a 900-minute unit: one card per player, from his latest full season with a 900-minute unit (most
minutes if two clubs; the partial 2026-27 season only if he has no full-season 900-minute unit). Shared by the app (/v3/cards, /v3/card/{pid}) and the PNG renderer (src/viz/game_card.py). Read-only; players by player_id.

OVR with its 90% range, position group, club (kit colours), block ratings as plain attributes, the Scout summary (PAR v2), age, and the
market value if one has been entered (app/data/market/bargains.json). No photos are fetched: a licensed photo is used only if a file
app/web/img/players/<player_id>.(jpg|png|webp) exists; otherwise initials on the club's kit colours.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
IMG = APP / "web" / "img" / "players"
PHOTO_EXT = (".jpg", ".png", ".webp")
MIN_MINUTES = 900
FOOTER = ("Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date 2026-12-07). "
          "Independent analysis, not affiliated with or endorsed by any club, league or data provider.")   # v5
GK_NOTE = ("Shot-stopping isn't included: over one season, differences between keepers are smaller than the noise. "
           "This rating covers distribution, claiming and errors.")     # v4.3: same text as src/ovr_v2_read.GK_NOTE (checked by tests)
GROUP_NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder",
              "W": "winger", "ST": "striker"}


def photo_file(pid: int, root: Path = IMG):
    """the licensed photo file for a player if one exists (jpg, png or webp), else None."""
    for ext in PHOTO_EXT:
        f = root / f"{int(pid)}{ext}"
        if f.exists():
            return f
    return None


def initials(name: str) -> str:
    parts = [w for w in str(name).replace("-", " ").split() if w and w[0].isalpha()]
    return ((parts[0][0] + parts[-1][0]) if len(parts) > 1 else str(name)[:2]).upper()


@lru_cache(maxsize=1)
def tables():
    P = pd.read_parquet(APP / "data" / "par_v2" / "par_v2.parquet", columns=["season", "player_id", "team_id", "player_name", "team", "group", "minutes"])
    import ovr_v2_read                                                # v4.2: OVR v2 (old OVR kept as onball_*)
    R = ovr_v2_read.overlay(pd.read_parquet(APP / "data" / "par" / "ratings.parquet"))
    S = pd.read_parquet(APP / "data" / "par_v2" / "scout_summaries_v2.parquet", columns=["season", "player_id", "team_id", "scout"])
    A = pd.read_parquet(ROOT / "data" / "par" / "ages_end_of_season.parquet", columns=["season", "player_id", "age"]).drop_duplicates(["season", "player_id"])
    clubs = {c["team_id"]: c for c in json.loads((APP / "content" / "clubs.json").read_text(encoding="utf-8"))["clubs"]}
    return P, R, S, A, clubs


@lru_cache(maxsize=1)
def eligible() -> pd.DataFrame:
    """one row per player: his latest full season (2024-25 or 2025-26) with a 900-minute unit, most minutes if two clubs that season;
    the partial 2026-27 season (rounds 1-10) only for players with no full-season 900-minute unit."""
    P = tables()[0]
    u = P[P.minutes >= MIN_MINUTES].copy()
    u["full"] = u.season != "2026-27"
    u = u.sort_values(["player_id", "full", "season", "minutes"])
    return u.groupby("player_id").tail(1).sort_values(["team", "player_name"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def v31_tables():
    """app/data/positions_v31 (src/position_relevance.py export) or None."""
    d = APP / "data" / "positions_v31"
    if not (d / "card_attributes_v31.parquet").exists():
        return None
    key = ["season", "player_id", "team_id"]
    CA = pd.read_parquet(d / "card_attributes_v31.parquet").set_index(key).sort_index()
    s42 = APP / "data" / "ovr_v2" / "scout_summaries_v42.parquet"       # v4.2: the v3.1 summary rule re-applied with OVR v2
    s43 = APP / "data" / "ovr_v43" / "scout_summaries_v43.parquet"      # v4.3: with the adopted OVR per group
    s5 = APP / "data" / "ovr_v3" / "scout_summaries_v5.parquet"         # v5: from the key measures, with OVR v3
    SS = pd.read_parquet(s5 if s5.exists() else s43 if s43.exists() else s42 if s42.exists() else d / "scout_summaries_v31.parquet").set_index(key).sort_index()
    lang = {m["key"]: m.get("plain_name") for m in json.loads((APP / "content" / "plain_language_v3.json").read_text(encoding="utf-8"))["metrics"]}
    cat = json.loads((ROOT / "data" / "positions_v2_1" / "catalogue.json").read_text(encoding="utf-8"))["metrics"]
    new = json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))["rules"]["new_metrics"]

    def names(m):
        if lang.get(m):
            return lang[m]
        if m in new:
            return new[m]["label"].replace(" per 90", "")
        return cat[m]["label"].replace(" per 90", "") if m in cat else m
    return CA, SS, names


@lru_cache(maxsize=1)
def v3_tables():
    """v5: OVR v3 per key measure (app/data/ovr_v3, src/ovr_v3_app.py) and the label map, or None."""
    d = APP / "data" / "ovr_v3"
    if not (d / "ovr_v3.parquet").exists():
        return None
    O = pd.read_parquet(d / "ovr_v3.parquet").set_index(["season", "player_id", "team_id"]).sort_index()
    km = json.loads((d / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]
    lab = json.loads((APP / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
    return O, km, lab


def fmt_value(v, e: dict | None) -> str:
    """same rule as app/v33.fmt"""
    if v is None:
        return "no data"
    if e and e.get("unit") == "pct":
        return f"{v:.0f}%"
    a = abs(v)
    return f"{v:.3f}" if a < 0.1 else f"{v:.2f}" if a < 10 else f"{v:.1f}"


def key_blocks(k: tuple, group: str) -> list | None:
    """v5: one bar per key measure: 75 + 8 z (unshrunk, risk flipped), clamped 55-97, with the value printed (same as app/v3.key_blocks)."""
    T = v3_tables()
    if T is None or k not in T[0].index:
        return None
    O, km, lab = T
    o = O.loc[k]
    num = lambda x: None if x is None or pd.isna(x) else float(x)  # noqa: E731
    out = []
    for i, m in enumerate(km[group]):
        mk, z, v = m["metric"], num(o.get(f"k{i}::z")), num(o.get(f"k{i}::value"))
        if z is not None and not math.isfinite(z):                   # SD 0 among regulars: z = 0 (config/ovr_v3.json)
            z = 0.0
        if mk == "gk_goals_prevented_p90":
            raw = num(o.get("gp_pooled")) if pd.notna(o.get("gp_pooled")) else num(o.get("gp_raw_season"))
            vt = "no data" if raw is None else f"{raw:+.2f} (noisy)"
            if z is None and raw is not None:                       # shrunk to the average (reliability 0): counted as average
                z, vt = 0.0, f"{raw:+.2f} (noisy; counted as average)"
        else:
            vt = fmt_value(v, lab.get(mk)) if v is not None else "no data: left out"
        out.append({"block": lab[mk]["label"] if mk in lab else mk, "short": m["named"], "metric": mk, "risk": m["role"] == "risk", "value": v,
                    "value_text": vt, "rating": None if z is None else float(min(97, max(55, math.floor(75 + 8 * z + 0.5)))),
                    "key_measure": True})
    return out


def market_entry(pid: int, market_file: Path | None = None):
    f = market_file or APP / "data" / "market" / "bargains.json"
    if not f.exists():
        return None
    e = json.loads(f.read_text(encoding="utf-8")).get("players", {}).get(str(int(pid)))
    return e if e and "market_value_gbp" in e else None


def card(pid: int, market_file: Path | None = None, img_root: Path = IMG) -> dict:
    E = eligible().set_index("player_id")
    if int(pid) not in E.index:
        raise KeyError(f"player {pid} has no 900-minute unit")
    u = E.loc[int(pid)]
    P, R, S, A, clubs = tables()
    k = (u.season, int(pid), int(u.team_id))
    r = R[(R.season == k[0]) & (R.player_id == k[1]) & (R.team_id == k[2])].iloc[0]
    s = S[(S.season == k[0]) & (S.player_id == k[1]) & (S.team_id == k[2])]
    age = A[(A.player_id == int(pid))].sort_values("season").age
    blocks = []                                                      # v3.4: the v2 area ratings (block::*) are retired from every page
    v31 = v31_tables()
    summary = s.iloc[0].scout if len(s) else None
    if v31 is not None:                                              # app v3.1: the group's top 4 used strengths + the v3.1 summary
        CA, SS, names = v31
        if k in CA.index:
            blocks = [{"block": names(a["metric"]), "rating": float(a["percentile"]), "metric": a["metric"]}
                      for a in json.loads(CA.loc[k].attributes) if a["percentile"] is not None]
        if k in SS.index:
            summary = SS.loc[k].scout
    import ovr_v2_read                                               # v5 amendment 1: coverage / no rating
    kb = key_blocks(k, u.group)
    if kb is not None:                                               # v5: the card bars are the key measures on the 75 scale
        blocks = kb
    ph = photo_file(pid, img_root)
    fnum = lambda x: None if pd.isna(x) else float(x)  # noqa: E731
    col = clubs.get(int(u.team_id), {"primary": "#4C8DFF", "secondary": "#F2F5FA"})
    return {"player_id": int(pid), "name": u.player_name, "initials": initials(u.player_name), "season": u.season, "team": u.team,
            "team_id": int(u.team_id), "group": u.group, "noun": GROUP_NOUN[u.group], "minutes": float(u.minutes),
            "age": int(age.iloc[-1]) if len(age) else None, "colours": {"primary": col["primary"], "secondary": col["secondary"]},
            "ovr": fnum(r.ovr), "ovr_lo90": fnum(r.ovr_lo90), "ovr_hi90": fnum(r.ovr_hi90), "blocks": blocks,
            "onball_ovr": fnum(r.get("onball_ovr")), "ovr_version": r.get("ovr_version"),
            "coverage": ovr_v2_read.coverage_text(r.get("n_key"), r.get("n_key_total")),        # v5 amendment 1
            "no_rating": ovr_v2_read.NO_RATING if pd.isna(r.ovr) else None,
            "gk_note": GK_NOTE if u.group == "GK" else None,                 # v4.3
            "summary": summary,
            "photo": f"/web/img/players/{ph.name}" if ph else None, "photo_file": str(ph) if ph else None,
            "market": None,                                          # v4.2: value, contract and wage moved to the player's Contract tab
            "footer": FOOTER}
