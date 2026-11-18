"""Animations: frames drawn with matplotlib (Agg), saved as GIF (Pillow) and MP4 (ffmpeg, only if installed).

Default 12 fps; each file must stay under 8 MB (GIFs are re-rendered at a lower resolution until they do).
The footer is drawn on every frame and also stored in the file (GIF comment, MP4 'comment' metadata).
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from . import pitch as P
from . import style

FPS = 12
MAX_BYTES = 8 * 1024 * 1024


def ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def render(draw, n_frames: int, size=(8.0, 4.5), dpi: int = 100, theme: str = "light", footer: str = "") -> list:
    """draw(fig, i) draws frame i on a cleared figure. Returns RGB PIL images."""
    import matplotlib.pyplot as plt
    fig = style.figure(size, theme)
    fig.set_dpi(dpi)
    frames = []
    for i in range(n_frames):
        fig.clf()
        with plt.rc_context(style.rc(theme)):
            draw(fig, i)
        style.add_footer(fig, footer, theme)
        fig.canvas.draw()
        frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"))
    plt.close(fig)
    return frames


def save_gif(frames: list, path, footer: str, fps: int = FPS, hold_last: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    durations = [int(round(1000 / fps))] * len(pal)
    durations[-1] = int(hold_last * 1000)
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True,
                comment=footer.encode("utf-8"), disposal=1)
    return path


def save_mp4(frames: list, path, footer: str, fps: int = FPS, hold_last: int = 2) -> Path | None:
    exe = ffmpeg()
    if not exe:
        return None
    path = Path(path)
    w, h = frames[0].size
    w2, h2 = w - w % 2, h - h % 2
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "medium",
           "-metadata", f"comment={footer}", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames + [frames[-1]] * (hold_last * fps):
        proc.stdin.write(np.asarray(f.crop((0, 0, w2, h2)), dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")
    return path


def animate(draw, n_frames: int, stem, footer: str, fps: int = FPS, size=(8.0, 4.5), dpi: int = 100,
            theme: str = "light", mp4: bool = True) -> list:
    """Render and save <stem>.gif (and <stem>.mp4 if ffmpeg exists). Returns the paths written."""
    stem = Path(stem)
    for attempt in range(4):
        frames = render(draw, n_frames, size, dpi, theme, footer)
        gif = save_gif(frames, stem.with_suffix(".gif"), footer, fps)
        if gif.stat().st_size <= MAX_BYTES:
            break
        dpi = int(dpi * 0.8)
    else:
        raise RuntimeError(f"{gif} is over 8 MB even at {dpi} dpi")
    out = [gif]
    if mp4:
        m = save_mp4(frames, stem.with_suffix(".mp4"), footer, fps)
        if m is not None:
            if m.stat().st_size > MAX_BYTES:
                raise RuntimeError(f"{m} is over 8 MB")
            out.append(m)
    return out


# ------------------------------------------------------------------------------------- ready-made animations
def line_race(series: dict, stem, footer: str, title: str, xlabel: str, ylabel: str, highlight: list | None = None,
              markers: list | None = None, steps_per_x: int = 1, fps: int = FPS, theme: str = "light",
              size=(8.0, 4.5), label_ends: bool = True, xticks=None, vlines: list | None = None) -> list:
    """Animated cumulative lines. series: {name: (xs, ys)} (step functions over a shared x range).
    highlight: names drawn in categorical colours (at most 3; others muted). markers: [(name, x, y, text)].
    vlines: [(x, label)] reference lines (e.g. half-time). Line-end labels are spread so they never overlap."""
    t = style.THEMES[theme]
    cols = style.palette(theme)
    highlight = list(highlight or [])[:3]
    color = {n: (cols[highlight.index(n)] if n in highlight else t["faint"]) for n in series}
    xmax = max(max(xs) for xs, _ in series.values())
    ymax = max(max(ys) for _, ys in series.values()) * 1.08 + 1e-9
    xs_all = np.linspace(0, xmax, int(xmax * steps_per_x) + 1)

    def value_at(xs, ys, x):
        i = np.searchsorted(xs, x, side="right") - 1
        return ys[i] if i >= 0 else 0.0

    def draw(fig, i):
        ax = fig.add_axes([0.08, 0.12, 0.74 if label_ends else 0.88, 0.76])
        x_now = xs_all[i]
        ends = {}
        for xv, lab in vlines or []:
            ax.axvline(xv, color=t["axis"], lw=0.9, ls=":", zorder=1)
            ax.text(xv, ymax * 0.98, f" {lab}", fontsize=7.5, color=t["muted"], va="top")
        for n, (xs, ys) in series.items():
            xs, ys = np.asarray(xs, float), np.asarray(ys, float)
            keep = xs <= x_now
            px = np.append(xs[keep], x_now)
            py = np.append(ys[keep], value_at(xs, ys, x_now))
            hl = n in highlight
            ax.step(px, py, where="post", color=color[n], lw=2.2 if hl else 1.1, alpha=1 if hl else 0.8, zorder=3 if hl else 2)
            ends[n] = py[-1]
        if label_ends:
            names = list(ends)
            pos = style.spread([ends[n] for n in names], ymax * (0.045 if len(names) > 3 else 0.06), upper=ymax * 0.98)
            for n, yv in zip(names, pos):
                hl = n in highlight
                ax.text(x_now + xmax * 0.01, yv, n, fontsize=7.5 if not hl else 8.5, color=t["ink"] if hl else t["muted"],
                        va="center", fontweight="semibold" if hl else "normal", clip_on=False)
        for name, mx, my, text in markers or []:
            if mx <= x_now:
                ax.scatter([mx], [my], s=36, color=color.get(name, t["ink"]), edgecolor=t["surface"], lw=1.2, zorder=4)
                ax.annotate(text, (mx, my), xytext=(4, 6), textcoords="offset points", fontsize=7, color=t["muted"])
        ax.set_xlim(0, xmax * 1.01)
        ax.set_ylim(0, ymax)
        if xticks:
            ax.set_xticks(xticks[0], xticks[1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    return animate(draw, len(xs_all), stem, footer, fps, size, theme=theme)


def pitch_sequence(steps: list, stem, footer: str, title: str, final_text: str, sub: int = 4, fps: int = FPS,
                   theme: str = "light", size=(8.0, 5.6)) -> list:
    """Replay of events on a full horizontal pitch, in the attacking team's frame.
    steps: [{"x", "y", "attacking": bool, "label": str, "shot": bool}]; the ball moves between consecutive
    event locations over `sub` frames; event locations stay marked; the last step is the shot to goal."""
    t = style.THEMES[theme]
    blue, orange = style.palette(theme)[:2]
    pts = [(s["x"], s["y"]) for s in steps]
    if steps and steps[-1].get("shot"):
        pts.append((P.L, P.W / 2 + steps[-1].get("goal_y_offset", 0.0)))
    n_moves = max(len(pts) - 1, 1)
    n_frames = n_moves * sub + 1

    def draw(fig, i):
        ax = fig.add_axes([0.02, 0.1, 0.96, 0.76])
        P.draw_pitch(ax, "full", "horizontal", theme)
        k, f = divmod(i, sub)
        k = min(k, len(pts) - 1)
        upto = min(k + 1, len(steps))
        for j in range(upto):
            s = steps[j]
            c = blue if s["attacking"] else orange
            ax.scatter([s["x"]], [s["y"]], s=46 if s["attacking"] else 30, color=c, edgecolor=t["surface"], lw=1, zorder=4,
                       marker="o" if s["attacking"] else "s")
            if j:
                a, b = pts[j - 1], pts[j]
                ax.plot([a[0], b[0]], [a[1], b[1]], color=t["faint"], lw=0.9, ls=(0, (3, 2)), zorder=2)
        if k < len(pts) - 1:
            a, b = np.array(pts[k]), np.array(pts[k + 1])
            ball = a + (b - a) * (f / sub)
        else:
            ball = np.array(pts[-1])
        ax.scatter([ball[0]], [ball[1]], s=60, color=t["ink"], edgecolor=t["surface"], lw=1.5, zorder=6)
        label = steps[min(k, len(steps) - 1)]["label"]
        fig.text(0.02, 0.945, title, fontsize=10.5, color=t["ink"], fontweight="semibold", va="center")
        fig.text(0.02, 0.89, f"Step {min(k + 1, len(steps))} of {len(steps)}: {label}", fontsize=9, color=t["muted"], va="center")
        fig.text(0.98, 0.89, "● attacking team   ■ defending team   ● ball", fontsize=7.5, color=t["muted"], ha="right",
                 va="center")
        if i == n_frames - 1:
            fig.text(0.02, 0.05, final_text, fontsize=10, color=t["ink"], fontweight="semibold")

    return animate(draw, n_frames, stem, footer, fps, size, theme=theme)


def pass_reel(passes: list, stem, footer: str, title: str, frames_per_pass: int = 10, hold: int = 8, fps: int = FPS,
              theme: str = "light", size=(8.0, 5.6)) -> list:
    """A highlight reel: one pass at a time on a full pitch (attacking frame), the ball travelling from start to
    end, then a short hold with its caption. passes: [{"x", "y", "end_x", "end_y", "caption", "value_label"}]."""
    t = style.THEMES[theme]
    blue = style.palette(theme)[0]
    per = frames_per_pass + hold
    n_frames = per * len(passes)

    def draw(fig, i):
        k, f = divmod(i, per)
        p = passes[k]
        ax = fig.add_axes([0.02, 0.1, 0.96, 0.76])
        P.draw_pitch(ax, "full", "horizontal", theme)
        frac = min(1.0, f / frames_per_pass)
        bx = p["x"] + (p["end_x"] - p["x"]) * frac
        by = p["y"] + (p["end_y"] - p["y"]) * frac
        ax.plot([p["x"], bx], [p["y"], by], color=blue, lw=2.2, zorder=3)
        ax.scatter([p["x"]], [p["y"]], s=44, color=blue, edgecolor=t["surface"], lw=1, zorder=4)
        ax.scatter([bx], [by], s=60, color=t["ink"], edgecolor=t["surface"], lw=1.5, zorder=5)
        fig.text(0.02, 0.945, title, fontsize=10.5, color=t["ink"], fontweight="semibold", va="center")
        fig.text(0.02, 0.89, f"{k + 1} of {len(passes)}: {p['caption']}", fontsize=9, color=t["muted"], va="center")
        if f >= frames_per_pass:
            fig.text(0.02, 0.05, p["value_label"], fontsize=10, color=t["ink"], fontweight="semibold")

    return animate(draw, n_frames, stem, footer, fps, size, theme=theme)


def panels_reveal(panels: list, stem, footer: str, title: str, xlabel: str, labels: list | None = None,
                  frames_per_point: int = 3, hold: int = 18, fps: int = FPS, theme: str = "light", size=(8.0, 5.6)) -> list:
    """Stacked panels sharing one x axis (never two y-scales on one axis), revealed point by point.
    panels: [{"ylabel", "y": values per x (1..n), "smooth": rolling values or None, "ref": (value, label) or None,
    "invert": bool (draw the axis upside down, e.g. PPDA where lower = more pressing), "fmt": "{:.1f}"}].
    labels: one caption per point (e.g. 'MD 7 v Arsenal'), shown above the panels."""
    t = style.THEMES[theme]
    cols = style.palette(theme)
    n = len(panels[0]["y"])
    xs = np.arange(1, n + 1)
    n_frames = n * frames_per_point + hold

    def draw(fig, i):
        k = min(n, i // frames_per_point + 1)
        fig.text(0.02, 0.955, title, fontsize=10.5, color=t["ink"], fontweight="semibold", va="center")
        if labels:
            fig.text(0.02, 0.91, labels[k - 1], fontsize=9, color=t["muted"], va="center")
        h = 0.74 / len(panels)
        for j, p in enumerate(panels):
            ax = fig.add_axes([0.1, 0.1 + (len(panels) - 1 - j) * (h + 0.025), 0.74, h - 0.02])
            y = np.asarray(p["y"], float)
            lo, hi = np.nanmin(y), np.nanmax(y)
            pad = (hi - lo) * 0.12 + 1e-9
            if p.get("ref"):
                ax.axhline(p["ref"][0], color=t["axis"], lw=1, ls="--", zorder=1)
                ax.text(n + 0.6, p["ref"][0], p["ref"][1], fontsize=7, color=t["muted"], va="center", clip_on=False)
            ax.scatter(xs[:k], y[:k], s=14, color=cols[j], alpha=0.55, lw=0, zorder=2)
            if p.get("smooth") is not None:
                sm = np.asarray(p["smooth"], float)
                ax.plot(xs[:k], sm[:k], color=cols[j], lw=2.2, zorder=3)
            ax.scatter([xs[k - 1]], [y[k - 1]], s=40, color=cols[j], edgecolor=t["surface"], lw=1.2, zorder=4)
            ax.text(xs[k - 1] + 0.4, y[k - 1], p.get("fmt", "{:.1f}").format(y[k - 1]), fontsize=8, color=t["ink"],
                    va="center", zorder=5)
            ax.set_xlim(0.5, n + 0.5)
            ax.set_ylim((hi + pad, lo - pad) if p.get("invert") else (lo - pad, hi + pad))
            ax.set_ylabel(p["ylabel"], fontsize=8.5)
            if j < len(panels) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(xlabel)

    return animate(draw, n_frames, stem, footer, fps, size, theme=theme)
