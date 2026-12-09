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


def overlay(R: pd.DataFrame, f: Path = FILE, f43: Path | None = FILE43) -> pd.DataFrame:
    if not f.exists() or "onball_ovr" in R.columns:
        return R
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
