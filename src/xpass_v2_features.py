"""xPass v2 context features (known before the pass). Writes data/model/xpass_v2/context_features.parquet:
one row per pass (event_uid) with

  START  how the current possession began, known at its start (possession definition shared with xG / xPass):
         start_open_play (1 = an open-play change of possession, 0 = a restart, kick-off or period start),
         restart_type (corner, free kick (attacking half / own half), penalty, throw-in, goal kick, kick-off, none),
         regain_x (x where the possession began, own frame), secs_since_regain (seconds since an open-play regain;
         missing for restarts). v1 already has poss_seconds_log and won_by.
  OPP    the DEFENDING team's pre-match style ratings (style-ratings-v1 filter, earlier matches only): a_mean and
         a_sd for log PPDA, pressing height, mix-adjusted block height, defensive height axis, space conceded deep
         axis, reception depth.
  OWN    the passing team's pre-match ratings: possession vs direct axis, passes per possession, verticality axis.

Never used: phase labels (they look 10 s ahead), smoothed full-season ratings (reporting only), anything post-pass.
Low-confidence ratings (each team's first 5 matches) are kept with their larger sd.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_v11 as v11  # noqa: E402
import xg_features as xf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "model" / "xpass_v2"
OPP_METRICS = {"log_ppda": "ppda", "press_height_m": "press_h", "block_height_mix_m": "block_h", "axis2": "def_height",
               "axis3": "deep_space", "recv_mean_x_m": "recv_x"}
OWN_METRICS = {"axis1": "poss_direct", "passes_per_possession": "ppp", "axis5": "vertical"}
START = {"num": ["regain_x", "secs_since_regain"], "bin": ["start_open_play"], "cat": ["restart_type"]}
OPP = {"num": [f"opp_{s}_{k}" for s in OPP_METRICS.values() for k in ("mean", "sd")]}
OWN = {"num": [f"own_{s}_{k}" for s in OWN_METRICS.values() for k in ("mean", "sd")]}
GROUPS = {"START": START, "OPP": OPP, "OWN": OWN}


def event_possessions(ev: pd.DataFrame) -> pd.DataFrame:
    """event_uid -> (match_id, poss_seq) with the shared possession definition."""
    parts = []
    for _, g in ev.groupby("match_id", sort=True):
        g = g.reset_index(drop=True)
        p = xf.possessions(g)
        parts.append(pd.DataFrame({"event_uid": g.event_uid.values[p.index], "match_id": g.match_id.values[p.index],
                                   "poss_seq": p.poss_id.values}))
    return pd.concat(parts, ignore_index=True)


def ratings_wide(metrics: dict, prefix: str) -> pd.DataFrame:
    pre = pd.read_parquet(cl.OUT / "style_ratings_prematch.parquet",
                          columns=["match_id", "team_id", "metric", "a_mean", "a_sd", "low_confidence"])
    pre = pre[pre.metric.isin(metrics)]
    w = pre.pivot_table(index=["match_id", "team_id"], columns="metric", values=["a_mean", "a_sd"])
    out = pd.DataFrame(index=w.index)
    for m, short in metrics.items():
        out[f"{prefix}_{short}_mean"] = w[("a_mean", m)]
        out[f"{prefix}_{short}_sd"] = w[("a_sd", m)]
    return out.reset_index()


def build(passes: pd.DataFrame, ev: pd.DataFrame | None = None) -> pd.DataFrame:
    if ev is None:
        import context_v12 as v12
        ev = v12.prepared_events()
    ep = event_possessions(ev)
    ph = pd.read_parquet(cl.OUT / "possession_phases_v1_1.parquet",
                         columns=["match_id", "poss_seq", "won_by", "start_x", "start_type", "restart_type"])
    d = passes[["event_uid", "match_id", "team_id", "poss_seconds", "won_by"]].merge(ep, on=["event_uid", "match_id"], how="left")
    d = d.merge(ph.rename(columns={"won_by": "poss_won_by"}), on=["match_id", "poss_seq"], how="left")
    assert d.poss_seq.notna().all(), "every pass belongs to a possession"
    assert (d.won_by == d.poss_won_by).all(), "same possession definition as the pass dataset"
    d["start_open_play"] = (d.poss_won_by.isin(cl.REGAIN) & (d.restart_type == "none")).astype(int)
    d["regain_x"] = d.start_x
    d["secs_since_regain"] = np.where(d.start_open_play == 1, d.poss_seconds, np.nan)
    m = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    d = d.merge(m, on="match_id", how="left")
    d["opponent_id"] = np.where(d.team_id == d.home_team_id, d.away_team_id, d.home_team_id)
    opp = ratings_wide(OPP_METRICS, "opp").rename(columns={"team_id": "opponent_id"})
    own = ratings_wide(OWN_METRICS, "own")
    d = d.merge(opp, on=["match_id", "opponent_id"], how="left").merge(own, on=["match_id", "team_id"], how="left")
    assert d[OPP["num"] + OWN["num"]].notna().all().all(), "every pass has pre-match ratings"
    cols = ["event_uid", "poss_seq", "opponent_id"] + [c for g in GROUPS.values() for v in g.values() for c in v]
    return d[cols]


def main() -> int:
    import xpass_model as xm
    OUT.mkdir(parents=True, exist_ok=True)
    passes = xm.load()
    f = build(passes)
    f.to_parquet(OUT / "context_features.parquet", index=False)
    print(f.shape)
    print(f.describe().T.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
