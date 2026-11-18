"""A 105 x 68 m pitch, the same style everywhere.

Coordinates are metres in the attacking team's frame: x 0 -> 105 toward the goal being attacked, y 0 -> 68.
kind: "full" or "half" (the attacking half, x 52.5 -> 105). orientation: "horizontal" (goal on the right)
or "vertical" (goal at the top). Use `to_plot(x, y, orientation)` to place data on the drawn pitch.
"""
from pathlib import Path

import numpy as np

from . import style

L, W = 105.0, 68.0
BOX_D, BOX_W, SIX_D, SIX_W, GOAL_W, SPOT, R = 16.5, 40.32, 5.5, 18.32, 7.32, 11.0, 9.15


def to_plot(x, y, orientation: str = "horizontal"):
    """Pitch metres -> plot coordinates (vertical: goal at the top, x up the page)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return (x, y) if orientation == "horizontal" else (W - y, x)


def draw_pitch(ax, kind: str = "full", orientation: str = "horizontal", theme: str = "light", lw: float = 1.0,
               pad: float = 2.0):
    t = style.THEMES[theme]
    c = t["pitch_line"]
    ax.set_facecolor(t["pitch"])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    def line(xs, ys):
        px, py = to_plot(xs, ys, orientation)
        ax.plot(px, py, color=c, lw=lw, solid_capstyle="butt", zorder=1)

    def rect(x0, y0, x1, y1):
        line([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])

    def arc(cx, cy, r, t0, t1):
        a = np.radians(np.linspace(t0, t1, 60))
        line(cx + r * np.cos(a), cy + r * np.sin(a))

    rect(0, 0, L, W)
    line([L / 2, L / 2], [0, W])
    arc(L / 2, W / 2, R, 0, 360)
    for gx, sgn in ((0, 1), (L, -1)):
        bx = gx + sgn * BOX_D
        rect(min(gx, bx), W / 2 - BOX_W / 2, max(gx, bx), W / 2 + BOX_W / 2)
        sx = gx + sgn * SIX_D
        rect(min(gx, sx), W / 2 - SIX_W / 2, max(gx, sx), W / 2 + SIX_W / 2)
        gb = gx - sgn * 1.5
        rect(min(gx, gb), W / 2 - GOAL_W / 2, max(gx, gb), W / 2 + GOAL_W / 2)
        spot = gx + sgn * SPOT
        px, py = to_plot([spot], [W / 2], orientation)
        ax.scatter(px, py, s=4, color=c, zorder=1)
        half = np.degrees(np.arccos((BOX_D - SPOT) / R))
        if sgn == 1:
            arc(spot, W / 2, R, -half, half)
        else:
            arc(spot, W / 2, R, 180 - half, 180 + half)
    px, py = to_plot([L / 2], [W / 2], orientation)
    ax.scatter(px, py, s=4, color=c, zorder=1)
    for cx, cy, a0 in ((0, 0, 0), (0, W, 270), (L, 0, 90), (L, W, 180)):
        arc(cx, cy, 1.0, a0, a0 + 90)
    x0 = L / 2 if kind == "half" else 0.0
    xs, ys = to_plot([x0 - (0 if kind == "half" else pad), L + pad], [-pad, W + pad], orientation)
    ax.set_xlim(min(xs), max(xs))
    ax.set_ylim(min(ys), max(ys))
    ax.set_aspect("equal")
    return ax


def pitch_figure(kind: str = "full", orientation: str = "horizontal", theme: str = "light", size="doc"):
    fig = style.figure(size, theme)
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.86])
    draw_pitch(ax, kind, orientation, theme)
    return fig, ax


def plot_pitch(path, footer: str, kind: str = "full", orientation: str = "horizontal", theme: str = "light",
               title: str | None = None) -> Path:
    """A blank pitch image (also a template check for the style)."""
    with style.theme(theme):
        fig, ax = pitch_figure(kind, orientation, theme)
        if title:
            ax.set_title(title, color=style.THEMES[theme]["ink"])
        return style.save(fig, path, footer, theme)
