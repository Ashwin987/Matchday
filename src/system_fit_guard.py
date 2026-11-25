"""One-time test guard for the system-fit model and the mover test (see config/system_fit_preregistration.json).

    from system_fit_guard import score_test_once
    result = score_test_once("mover_test", run)    # run() -> dict; raises if already scored or the registration changed
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_fit_prereg as reg  # noqa: E402

TESTS = ("development_kept_model_test", "mover_test")


def latest_round_ok() -> bool:
    import roles
    m = roles.allowed_matches()
    from qa_report import rounds_with_rearranged
    import pandas as pd
    man = pd.read_csv(roles.CLEAN / "manifest.csv")
    t = man[(man.status == "pass") & man.season.eq("2026/2027")]
    return len(t) == int((m.season == roles.TEST_SEASON).sum())


def score_test_once(name: str, run, marker: Path = reg.MARKER) -> dict:
    if name not in TESTS:
        raise ValueError(f"unknown test {name}")
    h = reg.verify()
    done = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    if name in done:
        raise RuntimeError(f"{name} was already scored on {done[name]['when']}; it is never scored again")
    if not latest_round_ok():
        raise RuntimeError("2026-27 matches after round 10 are present; the registered test set is rounds 1-10 only")
    done[name] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "settings_sha256": h}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(done, indent=1), encoding="utf-8")      # written BEFORE scoring: never twice
    return run()
