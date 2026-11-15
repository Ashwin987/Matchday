"""Compare match 1983850's per-team totals (from the batch output) with the page totals.

Run: python tests/check_totals.py   (after src/batch.py)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from verify import PASS_EXCLUDE, metric_masks  # noqa: E402

MATCH_ID = 1983850
TEAMS = ("Man Utd", "Aston Villa")
PAGE = {"shots": (26, 12), "passes": (502, 410), "tackles attempted": (34, 19),
        "touches": (696, 610), "interceptions": (12, 12), "clearances": (12, 36),
        "fouls": (18, 9), "offsides": (2, 0)}


def table(ev: pd.DataFrame) -> pd.DataFrame:
    masks = metric_masks(ev)
    # Raw variants, shown to document why the definitions above are needed.
    masks["passes (all Pass events)"] = ev.type == "Pass"
    masks["clearances (Clearance events)"] = ev.type == "Clearance"
    rows = []
    for name in ("shots", "passes (all Pass events)", "passes", "tackles attempted", "touches",
                 "interceptions", "clearances (Clearance events)", "clearances", "fouls", "offsides"):
        parsed = tuple(int((masks[name] & (ev.team == t)).sum()) for t in TEAMS)
        page = PAGE[name.split(" (")[0]]
        rows.append({"metric": name, "parsed": parsed, "page": page,
                     "difference": tuple(p - g for p, g in zip(parsed, page))})
    return pd.DataFrame(rows)


def main() -> int:
    m = pd.read_csv(ROOT / "data" / "clean" / "manifest.csv", dtype={"match_id": "Int64"})
    out_dir = m.loc[(m.match_id == MATCH_ID) & (m.status == "pass"), "output_dir"].iloc[0]
    ev = pd.read_parquet(ROOT / out_dir / "events.parquet")
    t = table(ev)
    show = t.assign(**{c: t[c].map(lambda v: f"{v[0]}-{v[1]}") for c in ("parsed", "page")},
                    difference=t.difference.map(lambda v: f"{v[0]:+d} / {v[1]:+d}"))
    print(show.to_string(index=False))
    print(f"\npasses exclude Pass events tagged {sorted(PASS_EXCLUDE)}; "
          "clearances include keeper punches. Per-player checks: see src/verify.py / batch.")
    bad = t[~t.metric.str.contains(r"\(") & (t.parsed != t.page)]
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
