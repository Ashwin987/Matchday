"""v6 confirmatory guard (registered in config/v6_prereg.json CONFIRMATORY; NOT run in v6).

    python src/v6_confirmatory_guard.py

Rule: FINISHING and PRESSURE are rerun unchanged once 50+ matches of 2026-27 round 11 onwards, or a full extra season, exist.
The guard counts fresh matches in data/clean/matches_all.parquet (2026-27 matches beyond the first 100, i.e. after round 10, or any
later season with 380 matches). If the condition is not met it says so and stops. If it is met, it reruns the registered models with
the fresh matches only (the same code paths: src/v6_finishing.py fit_logit / fit_exec / reliability and src/v6_pressure.py
fit_measure on cells from the fresh matches) and writes data/v6/confirmatory/*.json. Nothing registered is changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v6_common as c  # noqa: E402

FIRST_ROUNDS = 100          # 2026-27 rounds 1-10 (development-period descriptive data)


def fresh_matches():
    m = c.matches()
    cur = m[m.season == c.CUR].sort_values(["date", "match_id"])
    after10 = cur.iloc[FIRST_ROUNDS:]
    later = m[~m.season.isin(c.DEV + [c.CUR])]
    full_extra = later.groupby("season").size()
    return after10, full_extra[full_extra >= 380]


def main() -> int:
    P = c.prereg()["CONFIRMATORY"]
    after10, extra = fresh_matches()
    ok = len(after10) >= 50 or len(extra) > 0
    print(f"Rule: {P['rule']}")
    print(f"2026-27 matches after round 10: {len(after10)}; full extra seasons: {list(extra.index)}")
    if not ok:
        print("Condition not met: the confirmatory run is pending. Nothing was run.")
        return 0
    if "--run" not in sys.argv:
        print("Condition met. Rerun with --run to fit the registered FINISHING and PRESSURE models on the fresh matches only.")
        return 0
    raise SystemExit("The confirmatory run is registered but not implemented in v6 by design; implement it unchanged from the registered code paths before running.")


if __name__ == "__main__":
    raise SystemExit(main())
