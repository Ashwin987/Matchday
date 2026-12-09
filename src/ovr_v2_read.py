"""OVR v2 overlay (app v4.2), shared by the app (app/server.py) and the game cards (src/card_data.py).

overlay(R) takes the ratings table (app/data/par/ratings.parquet, unchanged on disk) and returns a copy where:
  ovr, ovr_lo90, ovr_hi90, ovr_pct, ovr_n_peers, ovr_peer_season  = OVR v2 (app/data/ovr_v2/ovr_v2.parquet)
  onball_ovr, onball_ovr_lo90, onball_ovr_hi90, onball_ovr_pct,
  onball_ovr_n_peers, onball_ovr_peer_season                       = the old OVR, renamed "On-ball value rating"
  area::<key>, composite, ovr_small_pool                            = OVR v2 details
Without the OVR v2 files the table is returned unchanged. Players by player_id.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "app" / "data" / "ovr_v2" / "ovr_v2.parquet"
KEY = ["season", "player_id", "team_id"]
OLD = ["ovr", "ovr_lo90", "ovr_hi90", "ovr_pct", "ovr_n_peers", "ovr_peer_season"]
ONBALL_NAME = "On-ball value rating"


def available(f: Path = FILE) -> bool:
    return f.exists()


def overlay(R: pd.DataFrame, f: Path = FILE) -> pd.DataFrame:
    if not f.exists() or "onball_ovr" in R.columns:
        return R
    O = pd.read_parquet(f)
    keep = KEY + ["ovr_v2", "ovr_v2_lo90", "ovr_v2_hi90", "ovr_v2_pct", "n_peers", "small_pool", "composite", "n_areas"] + \
        [c for c in O.columns if c.startswith("area::")]
    X = R.copy()
    for c in OLD:
        X[f"onball_{c}"] = X[c]
    X = X.drop(columns=OLD).merge(O[keep], on=KEY, how="left", validate="one_to_one")
    X = X.rename(columns={"ovr_v2": "ovr", "ovr_v2_lo90": "ovr_lo90", "ovr_v2_hi90": "ovr_hi90", "ovr_v2_pct": "ovr_pct", "n_peers": "ovr_n_peers",
                          "small_pool": "ovr_small_pool"})
    X["ovr_peer_season"] = X.season
    X["ovr_version"] = "v2"
    return X
