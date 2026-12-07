"""Game cards for every player (Part 3): every player with a 900-minute unit has a card (app and PNG), PhotoSlot falls back to initials,
licensed photo files are picked up by player_id, the photo checklist covers every card, and no card or index contains an external URL."""
import csv
import re
import struct
import sys
import zlib
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import card_data as cd  # noqa: E402

CARDS = ROOT / "reports" / "cards"
built = pytest.mark.skipif(not (CARDS / "index.html").exists(), reason="run python src/viz/game_card.py")


def png_info(p: Path):
    b = p.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", b[16:24])
    text, i = [], 8
    while i < len(b):
        n = struct.unpack(">I", b[i:i + 4])[0]
        t = b[i + 4:i + 8]
        d = b[i + 8:i + 8 + n]
        if t == b"tEXt":
            text.append(d.decode("latin-1"))
        elif t == b"zTXt":
            k, _, rest = d.partition(b"\x00")
            text.append(k.decode("latin-1") + zlib.decompress(rest[1:]).decode("latin-1"))
        elif t == b"iTXt":
            text.append(d.decode("utf-8", "replace"))
        i += 12 + n
    return w, h, text


def test_eligible_rule():
    E = cd.eligible()
    P = pd.read_parquet(ROOT / "app" / "data" / "par_v2" / "par_v2.parquet")
    u = P[P.minutes >= 900]
    assert set(E.player_id) == set(u.player_id) and E.player_id.is_unique
    for r in E.itertuples():
        mine = u[u.player_id == r.player_id]
        full = mine[mine.season != "2026-27"]
        exp = (full if len(full) else mine).season.max()
        assert r.season == exp


def test_photo_slot_falls_back_to_initials(tmp_path):
    import v3
    assert cd.photo_file(123761, tmp_path) is None and v3.photo_url(123761, tmp_path) is None
    c = cd.card(123761, img_root=tmp_path)
    assert c["photo"] is None and c["photo_file"] is None and c["initials"] == "BF"
    (tmp_path / "123761.webp").write_bytes(b"RIFF0000WEBP")
    assert cd.photo_file(123761, tmp_path).name == "123761.webp" and v3.photo_url(123761, tmp_path) == "/web/img/players/123761.webp"
    (tmp_path / "123761.jpg").write_bytes(b"\xff\xd8")
    assert v3.photo_url(123761, tmp_path).endswith(".jpg")                      # jpg first, then png, then webp
    assert not list((ROOT / "app" / "web" / "img" / "players").glob("*.[jp][pn]g")), "no photos are shipped"
    readme = (ROOT / "app" / "web" / "img" / "players" / "README.md").read_text(encoding="utf-8")
    assert "licence" in readme and "player_id" in readme and "400 x 400" in readme


def test_renderer_uses_photo_or_initials(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from viz import game_card as gc
    c = cd.card(123761, img_root=tmp_path)
    p1 = gc.render(c, tmp_path / "a.png")
    img = tmp_path / "123761.png"
    plt.imsave(img, np.zeros((40, 40, 3)))
    c2 = cd.card(123761, img_root=tmp_path)
    p2 = gc.render(c2, tmp_path / "b.png")
    for p in (p1, p2):
        w, h, text = png_info(p)
        assert (w, h) == (1080, 1350) and not any(re.search(r"https?:|//", t) for t in text)
    assert p1.read_bytes() != p2.read_bytes()


@built
def test_every_eligible_player_has_a_png_card():
    E = cd.eligible()
    for r in E.itertuples():
        f = CARDS / r.season / f"{r.player_id}.png"
        assert f.exists(), f
    for r in E.sample(25, random_state=1).itertuples():
        w, h, text = png_info(CARDS / r.season / f"{r.player_id}.png")
        assert (w, h) == (1080, 1350)
        assert any("Data: [DATA SOURCE & LICENCE]" in t for t in text)
        assert not any(re.search(r"https?:|//", t) for t in text)


@built
def test_index_and_checklist_have_no_external_urls():
    html = (CARDS / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"https?:|//|@import|url\(", html)
    srcs = re.findall(r'src="([^"]+)"', html)
    E = cd.eligible()
    assert len(srcs) == len(E) and all((CARDS / s).exists() for s in srcs)
    with open(ROOT / "data" / "market" / "photo_checklist.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == ["player_id", "name", "club", "has_photo"]
    assert {int(r["player_id"]) for r in rows} == set(E.player_id)
    for r in rows:
        assert r["has_photo"] == ("yes" if cd.photo_file(int(r["player_id"])) else "no")


def test_app_cards():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    D = c.get("/api/v3/cards", params={"team_id": 13}).json()
    E = cd.eligible()
    assert D["n"] == len(E) and len(D["cards"]) == int((E.team_id == 13).sum())
    assert sum(t["n"] for t in D["teams"]) == len(E)
    for k in D["cards"]:
        assert k["ovr_lo90"] <= k["ovr"] <= k["ovr_hi90"] and k["blocks"] and k["group"] and k["colours"]["primary"]
        assert k["market_info"]["status"] in ("missing", "entered") and "photo_file" not in k
        assert f"likely between {int(k['ovr_lo90'])} and {int(k['ovr_hi90'])}" in k["ovr_scout"]
    assert c.get("/api/v3/card/123761").status_code == 200
    non = pd.read_parquet(ROOT / "app" / "data" / "par_v2" / "par_v2.parquet").groupby("player_id").minutes.max()
    pid = int(non[non < 900].index[0])
    assert c.get(f"/api/v3/card/{pid}").status_code == 404
    js = (ROOT / "app" / "web" / "js" / "pages" / "cards.js").read_text(encoding="utf-8")
    assert "http" not in js
