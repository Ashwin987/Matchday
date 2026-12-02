"""Highlight reels: a player's top 10 actions (src/highlights.py) rendered into one 1080p MP4 (reports/highlights/).

    python src/viz/highlight_reel.py                     the four default reels (2025-26)
    python src/viz/highlight_reel.py <player_id> <season> [option]

Each clip is the full possession (phases v1.5) of one action, 3-5 s; a title card (name, season, total value of the 10
actions) and an end card (season value per 90). Frames are drawn with matplotlib (src/viz/style.py, src/viz/pitch.py) and
streamed into ffmpeg (src/viz/animate.py's ffmpeg). Chosen by model value, not by video; event data shows only the ball and
on-ball actions, no off-ball runs.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import highlights as hl  # noqa: E402
from viz import animate, pitch as PT, style  # noqa: E402

ROOT = SRC.parent
OUT = ROOT / "reports" / "highlights"
FPS = 12
SIZE, DPI = (19.2, 10.8), 100                     # 1920 x 1080
TITLE_S, END_S = 2.5, 2.5
DEFAULTS = [(123761, "value"), (367185, "value"), (319785, "ball_wins"), (276366, "saves")]   # Bruno, Saka, Milenkovic, Raya


class Writer:
    def __init__(self, path: Path, footer: str):
        exe = animate.ffmpeg()
        if not exe:
            raise RuntimeError("ffmpeg not found")
        w, h = int(SIZE[0] * DPI), int(SIZE[1] * DPI)
        self.p = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium",
                                   "-metadata", f"comment={footer}", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.n = 0

    def frame(self, fig):
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        self.p.stdin.write(np.ascontiguousarray(buf).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def season_value_p90(pid, season):
    pv = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "player_season_pv.parquet",
                         columns=["season", "player_id", "minutes", "rating_value_per90", "team"])
    r = pv[(pv.player_id == pid) & (pv.season == season)].sort_values("minutes")
    return (float(r.rating_value_per90.iloc[-1]), r.team.iloc[-1], float(r.minutes.iloc[-1])) if len(r) else (None, None, None)


def card_frames(W, fig, lines, seconds, th):
    for _ in range(int(seconds * FPS)):
        fig.clf()
        for i, (txt, size, col) in enumerate(lines):
            fig.text(0.5, 0.62 - i * 0.09, txt, ha="center", va="center", fontsize=size, color=col)
        W.frame(fig)


def clip_frames(W, fig, c, pid, th, cols, footer):
    acts = c["actions"]
    n = len(acts)
    dur = float(np.clip(3 + 0.06 * n, 3, 5))
    nf = int(dur * FPS)
    hold = max(4, int(0.15 * nf))
    move = nf - hold
    team0 = acts[0]["team_id"]
    for f in range(nf):
        fig.clf()
        ax = fig.add_axes([0.04, 0.12, 0.92, 0.72])
        PT.draw_pitch(ax, "full", "horizontal", "light", lw=1.0, pad=1.0)
        prog = min(1.0, f / max(1, move)) * n
        k = min(n - 1, int(prog))
        frac = prog - int(prog) if f < move else 1.0
        for j in range(k + (1 if f >= move else 0)):
            a = acts[j]
            mine = a["player_id"] == pid
            ex, ey = (a["end_x"] if a["end_x"] is not None else a["x"]), (a["end_y"] if a["end_y"] is not None else a["y"])
            col = cols[1] if mine else (cols[0] if a["team_id"] == team0 else th["faint"])
            ax.plot([a["x"], ex], [a["y"], ey], color=col, lw=3 if mine else 1.6, alpha=0.85, ls="--" if a["type"] == "carry" else "-")
            ax.scatter([a["x"]], [a["y"]], s=40 + min(900, abs(a["value"]) * 6000), color=cols[0] if a["value"] >= 0 else style.DIVERGING_POLES["under"],
                       alpha=0.45, lw=0, zorder=3)
            ax.text(a["x"] + 0.8, a["y"] + 1.0, (f"{a['player'].split()[-1]} " if mine and a["player"] else "") + f"{a['value']:+.3f}",
                    fontsize=14 if mine else 10, color=cols[1] if mine else th["muted"], fontweight="semibold" if mine else "normal", zorder=4)
        a = acts[k]
        ex, ey = (a["end_x"] if a["end_x"] is not None else a["x"]), (a["end_y"] if a["end_y"] is not None else a["y"])
        bx, by = a["x"] + (ex - a["x"]) * frac, a["y"] + (ey - a["y"]) * frac
        ax.scatter([bx], [by], s=260, color=th["ink"], edgecolor="white", lw=2, zorder=5)
        fig.text(0.04, 0.94, f"#{c['rank']}  {c['home']} v {c['away']}  ·  {c['date']}  ·  {c['minute']}'  ·  score then {c['score_before']}  ·  {c['phase']}",
                 fontsize=22, color=th["ink"], fontweight="semibold", va="center")
        who = a["player"] or ""
        fig.text(0.04, 0.885, f"{who}: {a['type'].replace('_', ' ')} ({a['result']}), value change {a['value']:+.3f}"
                 + (f"   ·   target action: {c['target_type'].replace('_', ' ')} {c['target_value']:+.3f}"), fontsize=16, color=th["muted"], va="center")
        fig.text(0.04, 0.06, hl.CAPTION, fontsize=13, color=th["muted"])
        fig.text(0.96, 0.06, footer, fontsize=11, color=th["faint"], ha="right")
        W.frame(fig)


def render(pid: int, season: str = "2025-26", option: str | None = None) -> Path:
    import matplotlib.pyplot as plt
    from build_player_tables import data_version
    th, cols = style.THEMES["light"], style.palette("light")
    U = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet")
    u = U[(U.player_id == pid) & (U.season == season)].sort_values("minutes")
    group = u.group.iloc[-1] if len(u) else None
    H = hl.highlights(pid, season, option, group)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"highlights_{pid}_{season}_{H['option']}.mp4"
    footer = style.footer_text(data_version(), "pv-v1.2 / phases v1.5", season, len(H["clips"]), "actions")
    W = Writer(path, footer)
    with style.theme("light"):
        fig = style.figure(SIZE, "light")
        fig.set_dpi(DPI)
        name = H["player"]
        card_frames(W, fig, [(name, 54, th["ink"]), (f"{season} · {H['option_label']}", 26, th["muted"]),
                             (f"Total value of the 10 actions: {H['total_value_of_10']:+.3f}", 30, cols[1]),
                             (hl.CAPTION, 15, th["muted"])], TITLE_S, th)
        for c in H["clips"]:
            clip_frames(W, fig, c, pid, th, cols, footer)
        v90, team, mins = season_value_p90(pid, season)
        card_frames(W, fig, [(name, 48, th["ink"]), (f"{season} · {team} · {mins:.0f} minutes" if team else season, 24, th["muted"]),
                             (f"Season value per 90 (pv-v1.2 rating value): {v90:+.3f}" if v90 is not None else "", 30, cols[0]),
                             ("Highlights chosen by model value, not by video", 15, th["muted"])], END_S, th)
        plt.close(fig)
    W.close()
    return path


if __name__ == "__main__":
    if len(sys.argv) > 2:
        print(render(int(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    else:
        for pid, opt in DEFAULTS:
            print(render(pid, "2025-26", opt))
