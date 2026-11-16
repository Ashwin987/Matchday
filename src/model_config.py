"""The one place that names the current xG model: config/xg_model.json.

    from model_config import current_xg
    cfg = current_xg()            # {"version": "xg-v1.1", "predictions": Path(...), ...}
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "xg_model.json"
PATH_KEYS = ("dir", "predictions", "player_season", "team_match", "team_season")


def xg_model(version: str | None = None) -> dict:
    """Settings of an xG model version (default: the current one), with paths resolved."""
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    version = version or cfg["current"]
    m = dict(cfg["models"][version])
    for k in PATH_KEYS:
        if k in m:
            m[k] = ROOT / m[k]
    return {"version": version, "data_version": cfg["data_version"], **m}


def current_xg() -> dict:
    return xg_model()
