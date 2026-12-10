"""OVR v3 + key measures (app v5): app-facing files built from data/ovr_v3/ (python src/ovr_v3.py first).

    python src/ovr_v3_app.py        -> data/ovr_v3/scout_summaries_v5.parquet, app/data/ovr_v3/ (read-only copies + meta.json)

Scout summaries from key measures only (config/key_measures_v1.json): the v3.1 summary rule (src/position_relevance.scout_summary, unchanged)
applied with each key strength measure as its own block (its percentile among the group's regulars), only key risk measures for the 'Watch:'
clause and the turnover / value-gained templates, and the OVR thresholds read on the percentile of the OVR v3 composite among the reference
regulars (the rule's thresholds are percentiles). Goalkeeper goals prevented is not a summary block (noisy over one season). The
'below_level' wording is the v4.2 one ("overall"). Writes only new files.
"""
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import par  # noqa: E402
import position_relevance as pr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "ovr_v3"
APP_OUT = ROOT / "app" / "data" / "ovr_v3"
KEY = ["season", "player_id", "team_id"]
REF_OF = {"2024-25": "2024-25", "2025-26": "2025-26", "2026-27": "2025-26"}
OLD_BELOW = "Below his position's level on value added; best area:"
NEW_BELOW = "Below his position's level overall; best area:"
# short names for key strength measures in summary sentences: (area words, person noun)
SHORT = {"gk_cross_claim_rate": ("claiming crosses", "cross-claimer"), "gk_sweeper_outside_p90": ("sweeping", "sweeper-keeper"),
         "gk_long_pcoe_per100": ("long distribution", "distributor"), "aerial_win_pct": ("winning headers", "aerial defender"),
         "aerial_above_exp_per_duel": ("aerial duels", "aerial player"), "tackles_won_padj": ("tackling", "tackler"),
         "interceptions_padj": ("interceptions", "reader of the game"), "prog_passes_p90": ("progressive passing", "progressive passer"),
         "recoveries_padj": ("ball recovery", "ball-winner"), "prog_carries_p90": ("carrying the ball forward", "ball-carrier"),
         "crosses_p90": ("crossing", "crosser"), "xa_p90": ("chance creation", "creator"), "sca_p90": ("shot creation", "creator"),
         "pcoe_per100": ("secure passing", "passer"), "gains_p90": ("adding value on the ball", "playmaker"),
         "passes_into_box_p90": ("passes into the box", "creator"), "npxg_p90": ("goal threat", "goal threat"),
         "pv_dribbling_p90": ("dribbling", "dribbler"), "take_ons_p90": ("taking players on", "dribbler"), "np_shots_p90": ("shooting", "shooter"),
         "box_touches_p90": ("getting into the box", "box presence"), "high_regains_padj": ("pressing", "presser")}
NOT_IN_SUMMARY = {"gk_goals_prevented_p90"}


def key_spec(K: dict, g: str) -> list:
    return [{"block": SHORT[m["metric"]][0].capitalize(), "metrics": [(m["metric"], m["direction"])], "rated": True}
            for m in K[g] if m["role"] == "strength" and m["metric"] not in NOT_IN_SUMMARY]


def summaries() -> pd.DataFrame:
    F = json.loads((ROOT / "data" / "positions" / "relevance_final.json").read_text(encoding="utf-8"))
    K = json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]
    cut = json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))["rules"]["apply"]["flag_from_pct"]
    FK = copy.deepcopy(F)                                              # the rule sees only the key measures as 'used'
    for g in FK["groups"]:
        keys = {m["metric"] for m in K[g]}
        FK["groups"][g]["used"] = {m: v for m, v in F["groups"][g]["used"].items() if m in keys}
    for m, (_, noun) in SHORT.items():                                 # person nouns for the templates (in-process only)
        par.BLOCK_NOUN.setdefault(SHORT[m][0].capitalize(), noun)
    SS = pd.read_parquet(ROOT / "data" / "positions" / "scout_summaries_v31.parquet")
    UM = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet").set_index(KEY)
    O = pd.read_parquet(SRC / "ovr_v3.parquet")
    ref = {}
    for (s, g), d in O[O.peer].groupby(["season", "group"]):
        c = d.c_star.to_numpy(float)
        ref[(s, g)] = np.sort(c[np.isfinite(c)])                       # amendment 1: units without a rating are not in the pool
    Oi = O.set_index(KEY)
    rows = []
    for r in SS.to_dict("records"):
        k = (r["season"], r["player_id"], r["team_id"])
        g = r["group"]
        spec = key_spec(K, g)
        row = {c: UM.at[k, c] for c in UM.columns if c.endswith("_pct")}
        for b in spec:
            m, _ = b["metrics"][0]
            row[f"block::{b['block']}"] = UM.at[k, f"{m}_pct"] if f"{m}_pct" in UM.columns else np.nan
        c = Oi.at[k, "c_star"] if k in Oi.index else np.nan
        pool = ref.get((REF_OF[r["season"]], g))
        row["ovr"] = float(100.0 * ((pool < c).sum() + 0.5 * (pool == c).sum()) / len(pool)) if pool is not None and np.isfinite(c) else None
        s = pr.scout_summary(row, spec, g, FK, cut)
        if not s:
            s = {"template": "none", "scout": "", "metrics": [], "analyst": {}}
        rows.append({**{c: r[c] for c in KEY + ["player_name", "team", "group"]}, "template": s["template"],
                     "scout": s["scout"].replace(OLD_BELOW, NEW_BELOW), "metrics": json.dumps(s["metrics"]),
                     "analyst": json.dumps({**s["analyst"], "rules": "v3.1 summary rule on key measures only (v5); OVR thresholds on the OVR v3 percentile"},
                                           default=float)})
    return pd.DataFrame(rows)


def main() -> int:
    S = summaries()
    old = pd.read_parquet(ROOT / "data" / "ovr_v2_amend1" / "scout_summaries_v43.parquet")[KEY + ["scout"]].rename(columns={"scout": "scout_v43"})
    S = S.merge(old, on=KEY, how="left", validate="one_to_one")
    S["changed"] = S.scout != S.scout_v43
    S.to_parquet(SRC / "scout_summaries_v5.parquet", index=False)
    print(f"summaries: {len(S)}, changed vs v4.3 {int(S.changed.sum())}; templates {S.template.value_counts().to_dict()}")
    APP_OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for n in ("ovr_v3.parquet", "reference.json", "checks.json", "summary.json", "scout_summaries_v5.parquet"):
        shutil.copy2(SRC / n, APP_OUT / n)
        files[n] = hashlib.sha256((APP_OUT / n).read_bytes()).hexdigest()
    for src, n in ((ROOT / "config" / "ovr_v3.json", "ovr_v3_config.json"), (ROOT / "config" / "key_measures_v1.json", "key_measures_v1.json"),
                   (ROOT / "config" / "ovr_v3_amendment_1.json", "ovr_v3_amendment_1.json")):
        shutil.copy2(src, APP_OUT / n)
        files[n] = hashlib.sha256((APP_OUT / n).read_bytes()).hexdigest()
    (APP_OUT / "meta.json").write_text(json.dumps({"source": "src/ovr_v3.py, src/ovr_v3_app.py", "files": files}, indent=1) + "\n",
                                       encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
