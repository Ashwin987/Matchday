"""OVR v2 (app v4.2): app-facing files built from data/ovr_v2/ (python src/ovr_v2.py first).

    python src/ovr_v2_app.py        -> data/ovr_v2/scout_summaries_v42.parquet, app/data/ovr_v2/ (read-only copies + meta.json)

Scout summaries: the v3.1 rule (src/position_relevance.scout_summary, unchanged) re-applied with OVR v2 in place of the old OVR. The rebuild
is first checked against the saved v3.1 summaries with the old OVR (must reproduce every one exactly). One wording change: the
'below_level' template said "on value added", which described the old OVR; with OVR v2 it says "overall". Writes only new files.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_relevance as pr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ovr_v2"
APP_OUT = ROOT / "app" / "data" / "ovr_v2"
KEY = ["season", "player_id", "team_id"]
OLD_BELOW = "Below his position's level on value added; best area:"
NEW_BELOW = "Below his position's level overall; best area:"


def spec_blocks(F: dict) -> dict:
    """the block spec exactly as src/position_relevance.block_ratings builds it."""
    spec0 = json.loads((ROOT / "data" / "par" / "block_spec.json").read_text(encoding="utf-8"))
    spec = {}
    for g, blocks in spec0.items():
        used = F["groups"][g]["used"]
        spec[g] = []
        for b in blocks:
            mets = [(m, used[m]["direction"]) for m, _ in b["metrics"] if m in used and used[m]["role"] == "strength"
                    and used[m]["direction"] in ("higher is good", "higher is bad")]
            spec[g].append({"block": b["block"], "metrics": mets, "rated": bool(mets)})
    return spec


def summaries(ovr_col: str, ratings: Path | None = None) -> pd.DataFrame:
    F = json.loads((ROOT / "data" / "positions" / "relevance_final.json").read_text(encoding="utf-8"))
    cut = json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))["rules"]["apply"]["flag_from_pct"]
    spec = spec_blocks(F)
    SS = pd.read_parquet(ROOT / "data" / "positions" / "scout_summaries_v31.parquet")
    UM = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet").set_index(KEY)
    O = pd.read_parquet(ratings or OUT / "ovr_v2.parquet").set_index(KEY)     # v4.3: any ratings file with the same keys
    rows = []
    for r in SS.to_dict("records"):
        k = (r["season"], r["player_id"], r["team_id"])
        a = json.loads(r["analyst"])
        row = {f"block::{b}": v for b, v in a["blocks"].items()}
        row.update({c: UM.at[k, c] for c in UM.columns if c.endswith("_pct")})
        o = O.at[k, ovr_col] if k in O.index else np.nan
        row["ovr"] = None if pd.isna(o) else float(o)
        s = pr.scout_summary(row, spec[r["group"]], r["group"], F, cut)
        rows.append({**{c: r[c] for c in KEY + ["player_name", "team", "group"]}, "template": s["template"], "scout": s["scout"],
                     "metrics": json.dumps(s["metrics"]), "analyst": json.dumps(s["analyst"], default=float),
                     "scout_v31": r["scout"], "template_v31": r["template"]})
    return pd.DataFrame(rows)


def main() -> int:
    old = summaries("onball_ovr")
    bad = old[(old.scout != old.scout_v31) | (old.template != old.template_v31)]
    assert bad.empty, f"rebuild does not reproduce the v3.1 summaries: {len(bad)} differ"
    S = summaries("ovr_v2")
    S["scout"] = S.scout.str.replace(OLD_BELOW, NEW_BELOW, regex=False)
    S["analyst"] = [json.dumps({**json.loads(a), "rules": "v3.1 rule (position relevance) with OVR v2 (v4.2)"}) for a in S.analyst]
    S["changed"] = (S.scout != S.scout_v31)
    S.to_parquet(OUT / "scout_summaries_v42.parquet", index=False)
    print(f"summaries: {len(S)}, changed {int(S.changed.sum())}; templates {S.template.value_counts().to_dict()}")
    APP_OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for n in ("ovr_v2.parquet", "checks.json", "summary.json", "scout_summaries_v42.parquet"):
        shutil.copy2(OUT / n, APP_OUT / n)
        files[n] = hashlib.sha256((APP_OUT / n).read_bytes()).hexdigest()
    shutil.copy2(ROOT / "config" / "ovr_v2.json", APP_OUT / "ovr_v2_config.json")
    files["ovr_v2_config.json"] = hashlib.sha256((APP_OUT / "ovr_v2_config.json").read_bytes()).hexdigest()
    (APP_OUT / "meta.json").write_text(json.dumps({"source": "src/ovr_v2.py, src/ovr_v2_app.py", "files": files}, indent=1) + "\n", encoding="utf-8",
                                       newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
