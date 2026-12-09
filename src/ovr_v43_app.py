"""OVR v2 amendment 1 (app v4.3): app-facing files built from data/ovr_v2_amend1/ (python src/ovr_v2_amend1.py first).

    python src/ovr_v43_app.py       -> data/ovr_v2_amend1/scout_summaries_v43.parquet, app/data/ovr_v43/ (read-only copies + meta.json)

The app's OVR is the adopted version per group (ovr_final: amendment 1 where it passed the acceptance rule, OVR v2 otherwise). Scout
summaries: the v4.2 rule (src/ovr_v2_app.summaries, unchanged) re-applied with ovr_final; rebuilt first with OVR v2 from the same file,
which must reproduce the v4.2 summaries exactly. Writes only new files.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ovr_v2_app as a42  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "ovr_v2_amend1"
APP_OUT = ROOT / "app" / "data" / "ovr_v43"
RATINGS = SRC / "ovr_amend1.parquet"


def build(col: str) -> pd.DataFrame:
    S = a42.summaries(col, RATINGS)
    S["scout"] = S.scout.str.replace(a42.OLD_BELOW, a42.NEW_BELOW, regex=False)
    return S


def main() -> int:
    v42 = pd.read_parquet(ROOT / "data" / "ovr_v2" / "scout_summaries_v42.parquet")
    chk = build("ovr_v2").merge(v42[a42.KEY + ["scout", "template"]], on=a42.KEY, suffixes=("", "_v42"), validate="one_to_one")
    bad = chk[(chk.scout != chk.scout_v42) | (chk.template != chk.template_v42)]
    assert bad.empty, f"rebuild does not reproduce the v4.2 summaries: {len(bad)} differ"
    S = build("ovr_final")
    S["analyst"] = [json.dumps({**json.loads(a), "rules": "v3.1 rule (position relevance) with the adopted OVR (v4.3: OVR v2 amendment 1 where adopted)"})
                    for a in S.analyst]
    S = S.merge(v42[a42.KEY + ["scout"]].rename(columns={"scout": "scout_v42"}), on=a42.KEY, validate="one_to_one")
    S["changed"] = S.scout != S.scout_v42
    S.to_parquet(SRC / "scout_summaries_v43.parquet", index=False)
    print(f"summaries: {len(S)}, changed vs v4.2 {int(S.changed.sum())}")
    APP_OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for n in ("ovr_amend1.parquet", "checks.json", "summary.json", "scout_summaries_v43.parquet"):
        shutil.copy2(SRC / n, APP_OUT / n)
        files[n] = hashlib.sha256((APP_OUT / n).read_bytes()).hexdigest()
    shutil.copy2(ROOT / "config" / "ovr_v2_amendment_1.json", APP_OUT / "ovr_v2_amendment_1_config.json")
    files["ovr_v2_amendment_1_config.json"] = hashlib.sha256((APP_OUT / "ovr_v2_amendment_1_config.json").read_bytes()).hexdigest()
    (APP_OUT / "meta.json").write_text(json.dumps({"source": "src/ovr_v2_amend1.py, src/ovr_v43_app.py", "files": files}, indent=1) + "\n",
                                       encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
