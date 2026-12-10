"""OVR v2 overlay (app v4.2), shared by the app (app/server.py) and the game cards (src/card_data.py).

overlay(R) takes the ratings table (app/data/par/ratings.parquet, unchanged on disk) and returns a copy where:
  ovr, ovr_lo90, ovr_hi90, ovr_pct, ovr_n_peers, ovr_peer_season  = OVR v2 (app/data/ovr_v2/ovr_v2.parquet)
  onball_ovr, onball_ovr_lo90, onball_ovr_hi90, onball_ovr_pct,
  onball_ovr_n_peers, onball_ovr_peer_season                       = the old OVR, renamed "On-ball value rating"
  area::<key>, composite, ovr_small_pool                            = OVR v2 details
Without the OVR v2 files the table is returned unchanged. Players by player_id.
v4.3: when app/data/ovr_v43/ovr_amend1.parquet exists, ovr* is the adopted version per group (ovr_final: OVR v2 amendment 1 where it
passed its acceptance rule, OVR v2 otherwise), area::<key> holds that version's area scores and ovr_version says which ("v2" or "v2-a1").
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "app" / "data" / "ovr_v2" / "ovr_v2.parquet"
FILE43 = ROOT / "app" / "data" / "ovr_v43" / "ovr_amend1.parquet"
KEY = ["season", "player_id", "team_id"]
OLD = ["ovr", "ovr_lo90", "ovr_hi90", "ovr_pct", "ovr_n_peers", "ovr_peer_season"]
ONBALL_NAME = "On-ball value rating"
GK_NOTE = ("Shot-stopping isn't included: over one season, differences between keepers are smaller than the noise. "
           "This rating covers distribution, claiming and errors.")                          # v4.3: goalkeeper cards and Analyst view
ST_NOTE = "The striker rating tracks overall value only loosely; use it alongside npxG and points above replacement."   # v4.3


def available(f: Path = FILE) -> bool:
    return f.exists()


def adopted(O: pd.DataFrame) -> pd.DataFrame:
    """v4.3: the adopted version per row: ovr_v2* columns and area::* replaced by amendment 1's where the group adopted it."""
    O = O.copy()
    a1 = (O.version == "amendment 1").to_numpy()
    for c in ("", "_lo90", "_hi90", "_pct"):
        O[f"ovr_v2{c}"] = O[f"ovr_final{c}"]
    for c in [c for c in O.columns if c.startswith("area::")]:
        O[c] = O[c].astype(float).where(~a1)
    for c in [c for c in O.columns if c.startswith("area_a1::")]:
        k = "area::" + c.split("::", 1)[1]
        O[k] = O[k].astype(float).where(~a1, O[c])
    O["composite"] = O.composite.where(~a1, O.composite_a1)
    O["ovr_version"] = ["v2-a1" if x else "v2" for x in a1]
    return O


FILE_V3 = ROOT / "app" / "data" / "ovr_v3" / "ovr_v3.parquet"
REF_OF = {"2024-25": "2024-25", "2025-26": "2025-26", "2026-27": "2025-26"}


NO_RATING = "Not enough data for an overall rating"                  # v5 amendment 1 (config/ovr_v3_amendment_1.json)


def coverage_text(n, m) -> str | None:
    """'based on N of M key measures' when a key measure is missing (amendment 1)."""
    try:
        n, m = int(n), int(m)
    except (TypeError, ValueError):
        return None
    return f"based on {n} of {m} key measures" if n < m else None


def overlay_v3(R: pd.DataFrame, f3: Path = FILE_V3) -> pd.DataFrame:
    """v5: ovr* = OVR v3 (key measures, 75 = position average); the old OVR stays as onball_*; OVR v2 (adopted) kept as ovr_v2* for history."""
    O = pd.read_parquet(f3)
    reg = O[O.peer]
    pools = {k: d.c_star.dropna().to_numpy(float) for k, d in reg.groupby(["season", "group"])}   # amendment 1: unrated units left out
    pct = [float(100.0 * ((p < c).sum() + 0.5 * (p == c).sum()) / len(p)) if (p := pools.get((REF_OF[s], g))) is not None and pd.notna(c) else float("nan")
           for s, g, c in zip(O.season, O.group, O.c_star)]
    O = O.assign(ovr_pct=pct, ovr_n_peers=[len(pools.get((REF_OF[s], g), [])) for s, g in zip(O.season, O.group)])
    X = R.copy()
    for c in OLD:
        X[f"onball_{c}"] = X[c]
    keep = KEY + ["ovr_v3", "ovr_v3_lo90", "ovr_v3_hi90", "ovr_pct", "ovr_n_peers", "c_star", "composite", "ovr_v2", "ovr_v2_lo90", "ovr_v2_hi90"]
    keep += [c for c in ("n_key", "n_key_total") if c in O.columns]    # amendment 1: key measures available / total
    X = X.drop(columns=OLD).merge(O[keep], on=KEY, how="left", validate="one_to_one")
    X = X.rename(columns={"ovr_v3": "ovr", "ovr_v3_lo90": "ovr_lo90", "ovr_v3_hi90": "ovr_hi90"})
    X["ovr_small_pool"] = False
    X["ovr_peer_season"] = [REF_OF[s] for s in X.season]
    X["ovr_version"] = "v3"
    return X


def overlay(R: pd.DataFrame, f: Path = FILE, f43: Path | None = FILE43, f3: Path | None = FILE_V3) -> pd.DataFrame:
    if not f.exists() or "onball_ovr" in R.columns:
        return R
    if f3 is not None and f3.exists():                                 # v5: OVR v3
        return overlay_v3(R, f3)
    O = adopted(pd.read_parquet(f43)) if f43 is not None and f43.exists() else pd.read_parquet(f).assign(ovr_version="v2")
    keep = KEY + ["ovr_v2", "ovr_v2_lo90", "ovr_v2_hi90", "ovr_v2_pct", "n_peers", "small_pool", "composite", "n_areas", "ovr_version"] + \
        [c for c in O.columns if c.startswith("area::")]
    X = R.copy()
    for c in OLD:
        X[f"onball_{c}"] = X[c]
    X = X.drop(columns=OLD).merge(O[keep], on=KEY, how="left", validate="one_to_one")
    X = X.rename(columns={"ovr_v2": "ovr", "ovr_v2_lo90": "ovr_lo90", "ovr_v2_hi90": "ovr_hi90", "ovr_v2_pct": "ovr_pct", "n_peers": "ovr_n_peers",
                          "small_pool": "ovr_small_pool"})
    X["ovr_peer_season"] = X.season
    return X
