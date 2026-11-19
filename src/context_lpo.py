"""Leave-player-out descriptors: a team's match descriptors recomputed with one player's actions removed.

    from context_lpo import team_descriptors_without_player
    with_, without = team_descriptors_without_player(match_id, team_id, player_id)

Every event of that player (any type) is dropped from the match's events; possessions, game state and every
v1 / v1.1 / v1.2 descriptor are then rebuilt with the same code as the context layer (context_layer, context_v11
with the frozen development mix weights). The possession definition itself is not changed: it is simply applied
to the events that remain. Used later by the player models.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_v11 as v11  # noqa: E402

DESCRIPTORS = list(cl.DESCRIPTORS) + list(v11.NEW_MEASURES) + ["offside_trap_usage"]


def mix_weights() -> dict:
    return json.loads((cl.OUT / "mix_weights_v1_1.json").read_text())["weights"]


def descriptors_from_events(ev: pd.DataFrame, mt: pd.DataFrame, fm: pd.DataFrame, gk: dict, weights: dict,
                            version: str = "lpo") -> pd.DataFrame:
    """Descriptors for every team of the given match(es), from raw events (same columns as events_all)."""
    p = cl.prepare(ev, mt, gk)
    poss = pd.concat([cl.match_possessions(g, {}) for _, g in p.groupby("match_id", sort=True)], ignore_index=True)
    tm = cl.team_match_style(p, poss, mt, fm, version)
    t = v11.build_measures(p, tm, weights=weights)["table"]
    for s in v11.SFX:
        t[f"offside_trap_usage{s}"] = t[f"n_offsides_against{s}"]
    return t


def without_player(ev: pd.DataFrame, player_id) -> pd.DataFrame:
    pid = ev.player_id.astype("Int64")
    return ev[(pid != int(player_id)).fillna(True)].reset_index(drop=True)      # events with no player stay


def team_descriptors_without_player(match_id: int, team_id: int, player_id: int, inputs: dict | None = None,
                                    weights: dict | None = None) -> tuple[pd.Series, pd.Series]:
    """(descriptors with every player, descriptors without `player_id`) for `team_id` in `match_id`."""
    inp = cl.load_inputs({int(match_id)}) if inputs is None else inputs
    w = mix_weights() if weights is None else weights
    full = descriptors_from_events(inp["events"], inp["matches"], inp["formations"], inp["gk"], w)
    lpo = descriptors_from_events(without_player(inp["events"], player_id), inp["matches"], inp["formations"], inp["gk"], w)
    pick = lambda t: t[(t.match_id == match_id) & (t.team_id == team_id)].iloc[0][DESCRIPTORS]  # noqa: E731
    return pick(full), pick(lpo)
