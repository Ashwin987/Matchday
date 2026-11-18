"""Visuals toolkit and built visuals: non-empty files, footers present, no 2026-27 finishing, no external URLs."""
import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viz import animate, interactive, pitch, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

VIS = ROOT / "reports" / "visuals"
built = pytest.mark.skipif(not (VIS / "manifest.csv").exists(), reason="visuals not built")
FOOT = style.footer_text("pl-test", "xg-test", "2025-26", 1234)
URL = re.compile(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.I)


def test_footer_text_format():
    assert FOOT == "pl-test · xg-test · 2025-26 · 1,234 shots"
    assert style.footer_text("d", None, "s", None) == "d · no model · s"


@pytest.mark.parametrize("kind", ["full", "half"])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_pitch_png_is_written_with_footer(tmp_path, kind, orientation, theme):
    p = pitch.plot_pitch(tmp_path / f"p_{kind}_{orientation}_{theme}.png", FOOT, kind, orientation, theme, title="t")
    assert p.exists() and p.stat().st_size > 2000
    assert Image.open(p).info.get("Description") == FOOT


def test_to_plot_vertical_puts_the_goal_at_the_top():
    px, py = pitch.to_plot([105.0, 52.5], [34.0, 0.0], "vertical")
    assert py[0] == 105 and px[0] == 34 and px[1] == 68


def test_colour_system():
    assert len(style.palette("light")) == 8 and len(style.palette("dark")) == 8
    assert style.seq_cmap("light")(0.0) != style.seq_cmap("light")(1.0)
    mid = style.div_cmap("light")(0.5)
    assert abs(mid[0] - mid[2]) < 0.05                         # neutral grey midpoint


def test_line_race_writes_gif_and_mp4_with_footer(tmp_path):
    series = {"A": ([0, 2, 5], [0, 0.4, 0.9]), "B": ([0, 3, 5], [0, 0.2, 0.3])}
    paths = animate.line_race(series, tmp_path / "race", FOOT, "t", "x", "y", highlight=["A", "B"],
                              markers=[("A", 2, 0.4, "goal")], steps_per_x=1, size=(4, 2.4))
    gif = paths[0]
    assert gif.suffix == ".gif" and 0 < gif.stat().st_size < animate.MAX_BYTES
    im = Image.open(gif)
    assert im.info.get("comment", b"").decode() == FOOT and getattr(im, "n_frames", 1) == 6
    if animate.ffmpeg():
        assert paths[1].suffix == ".mp4" and FOOT.encode() in paths[1].read_bytes()


def test_pitch_sequence_writes_an_animation(tmp_path):
    steps = [{"x": 40, "y": 30, "attacking": True, "label": "pass"}, {"x": 60, "y": 40, "attacking": False, "label": "duel"},
             {"x": 95, "y": 34, "attacking": True, "label": "shot", "shot": True}]
    paths = animate.pitch_sequence(steps, tmp_path / "seq", FOOT, "t", "Goal · xG 0.30", sub=2, size=(4, 2.8))
    assert paths[0].stat().st_size > 0 and Image.open(paths[0]).info["comment"].decode() == FOOT


def _small_data():
    shots = {"x": [95.0, 88.0], "y": [34.0, 20.0], "xg": [0.4, 0.05], "lo": [0.3, 0.03], "hi": [0.5, 0.07], "goal": [1, 0],
             "s": [0, 0], "t": [0, 1], "p": [0, 1], "b": [0, 0], "c": [0, 0], "m": [0, 0], "min": [10, 50],
             "con": ["distance +0.5", "angle -0.2"]}
    lk = {"seasons": ["2025-26"], "teams": ["A", "B"], "players": ["P1", "P2"], "bodies": ["right foot"],
          "situations": ["open play"], "matches": ["A 1-0 B"]}
    return shots, lk


def test_interactive_pages_are_self_contained_with_footer(tmp_path):
    shots, lk = _small_data()
    a = interactive.shot_explorer(tmp_path / "e.html", {"shots": shots, "lk": lk}, FOOT, "Explorer", "sub")
    players = [{"name": "P1", "s": 0, "t": 0, "minutes": 900, "npxg": 0.4, "npxg_lo": 0.3, "npxg_hi": 0.5, "npxg90": 0.04,
                "goals": 1, "gmx": 0.6, "gmx_lo": -1, "gmx_hi": 1, "beyond": False, "xa": 0, "shots": [0]},
               {"name": "P2", "s": 0, "t": 1, "minutes": 900, "npxg": 0.05, "npxg_lo": 0.03, "npxg_hi": 0.07, "npxg90": 0.01,
                "goals": 0, "gmx": -0.05, "gmx_lo": -1, "gmx_hi": 0, "beyond": False, "xa": 0, "shots": [1]}]
    b = interactive.player_comparison(tmp_path / "c.html", {"shots": shots, "lk": lk, "players": players}, FOOT, "Compare", "s")
    for p in (a, b):
        t = p.read_text(encoding="utf-8")
        assert p.stat().st_size > 2000 and FOOT in t and "prefers-color-scheme: dark" in t
        assert not URL.search(t) and "<script src" not in t and "<link" not in t


def test_dev_only_guard_rejects_2026_27():
    with pytest.raises(ValueError):
        bv.dev_only(pd.DataFrame({"season": ["2025-26", "2026-27"]}))
    assert len(bv.dev_only(pd.DataFrame({"season": ["2024-25"]}))) == 1


def test_gallery_template_is_self_contained():
    t = bv.TEMPLATE.read_text(encoding="utf-8")
    assert all(k in t for k in ("{{TITLE}}", "{{SECTIONS}}", "{{FOOTER}}")) and not URL.search(t)


def test_reports_are_ignored_by_git():
    assert "reports/" in (ROOT / ".gitignore").read_text().splitlines()


# --------------------------------------------------------------------------------------------- built output
def _manifest():
    with (VIS / "manifest.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@built
def test_every_visual_in_the_manifest_exists_and_is_not_empty():
    rows = _manifest()
    assert len(rows) >= 30
    for r in rows:
        p = VIS / r["file"]
        assert p.exists() and p.stat().st_size > 0, r["file"]
        assert r["type"] in ("static", "interactive", "animated") and r["data_version"] and r["created"]
        if r["type"] == "animated":
            assert p.stat().st_size < animate.MAX_BYTES, r["file"]
    assert (VIS / "index.html").exists()


@built
def test_built_files_carry_their_footer():
    for r in _manifest():
        p = VIS / r["file"]
        if p.suffix == ".png":
            d = Image.open(p).info.get("Description", "")
        elif p.suffix == ".gif":
            d = Image.open(p).info.get("comment", b"").decode()
        elif p.suffix == ".html":
            d = re.search(r"<footer>(.*?)</footer>", p.read_text(encoding="utf-8")).group(1)
        else:                                            # MP4: footer stored in the 'comment' metadata
            d = p.read_bytes().decode("latin-1")
        assert r["data_version"] in d, r["file"]
        if r["model_version"]:
            assert r["model_version"] in d, r["file"]


@built
def test_no_2026_27_goals_minus_xg_anywhere():
    for r in _manifest():
        if r["section"] in ("xg", "xpass"):          # model visuals: development seasons only
            assert "2026-27" not in r["season"] and "2026-27" not in r["caption"], r["file"]
            p = VIS / r["file"]
            if p.suffix == ".html":
                assert "2026-27" not in p.read_text(encoding="utf-8"), r["file"]
            elif p.suffix == ".png":
                assert "2026-27" not in Image.open(p).info.get("Description", ""), r["file"]
            elif p.suffix == ".gif":
                assert "2026-27" not in Image.open(p).info.get("comment", b"").decode(), r["file"]
    data = json.loads(re.search(r'id="data">(.*?)</script>', (VIS / "xg" / "player_comparison.html").read_text(encoding="utf-8"),
                                re.S).group(1))
    assert data["lk"]["seasons"] == bv.DEV


@built
def test_html_files_contain_no_external_urls():
    for p in VIS.rglob("*.html"):
        t = p.read_text(encoding="utf-8")
        assert not URL.search(t), (p, URL.search(t).group(0))
        assert "<script src" not in t and "<link " not in t, p
