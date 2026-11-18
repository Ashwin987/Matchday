"""One colour system, fonts, sizes and the footer for every visual.

Colours follow a validated, colourblind-safe reference palette:
- categorical: eight hues in a fixed order (never cycled). Scatter-type charts use at most the first three
  (validated all-pairs: worst CVD dE 9.2 light / 9.4 dark); line and bar charts may use all eight. Slot 3
  (aqua) is below 3:1 contrast on the light surface, so any chart using it carries direct labels or a legend.
- sequential (probabilities: xG, xPass): one blue ramp, light -> dark.
- diverging (over / under expected): blue <-> red with a neutral grey midpoint.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
}
SEQUENTIAL = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
              "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
DIVERGING_POLES = {"under": "#d03b3b", "over": "#2a78d6"}       # red = under expected, blue = over expected
THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "muted": "#52514e", "faint": "#8d8c87", "grid": "#e9e8e3",
              "axis": "#c9c8c2", "mid": "#f0efec", "pitch": "#fcfcfb", "pitch_line": "#a3a29c"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "muted": "#c3c2b7", "faint": "#8a897f", "grid": "#2c2c2a",
             "axis": "#4a4a46", "mid": "#383835", "pitch": "#1a1a19", "pitch_line": "#6b6a64"},
}
FONTS = ["Segoe UI", "Calibri", "DejaVu Sans"]
SIZES = {"slide": (13.333, 7.5), "doc": (7.5, 4.6), "doc_tall": (7.5, 10.0), "square": (7.0, 7.0),
         "wide": (12.0, 6.75)}
DPI = 150


def palette(theme: str = "light") -> list:
    return list(CATEGORICAL[theme])


def seq_cmap(theme: str = "light") -> LinearSegmentedColormap:
    steps = SEQUENTIAL if theme == "light" else list(reversed(SEQUENTIAL))
    return LinearSegmentedColormap.from_list(f"seq_{theme}", steps)


def div_cmap(theme: str = "light") -> LinearSegmentedColormap:
    mid = THEMES[theme]["mid"]
    return LinearSegmentedColormap.from_list(
        f"div_{theme}", ["#8f2424", DIVERGING_POLES["under"], "#f0a3a3", mid, "#9ec5f4", DIVERGING_POLES["over"], "#184f95"])


def rc(theme: str = "light") -> dict:
    t = THEMES[theme]
    return {"font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": 9.5,
            "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
            "axes.edgecolor": t["axis"], "axes.labelcolor": t["ink"], "axes.titlecolor": t["ink"],
            "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
            "grid.color": t["grid"], "grid.linewidth": 0.8, "xtick.color": t["muted"], "ytick.color": t["muted"],
            "text.color": t["ink"], "legend.frameon": False, "lines.linewidth": 2.0, "axes.prop_cycle":
                matplotlib.cycler(color=CATEGORICAL[theme])}


def theme(name: str = "light"):
    """Context manager applying the theme to everything drawn inside it (figures, axes, text)."""
    return plt.rc_context(rc(name))


def footer_text(data_version: str, model_version: str | None, season: str, n: int | None, unit: str = "shots") -> str:
    """e.g. 'pl-2024-27-v1 · xg-v1.2 · 2025-26 · 9,503 shots'."""
    parts = [data_version, model_version or "no model", season]
    if n is not None:
        parts.append(f"{n:,} {unit}")
    return " · ".join(parts)


def add_footer(fig, text: str, theme: str = "light") -> None:
    fig.text(0.995, 0.006, text, ha="right", va="bottom", fontsize=7, color=THEMES[theme]["faint"])


def figure(size: str | tuple = "doc", theme: str = "light", **kw):
    with plt.rc_context(rc(theme)):
        fig = plt.figure(figsize=SIZES.get(size, size) if isinstance(size, str) else size, **kw)
    return fig


def save(fig, path, footer: str, theme: str = "light", dpi: int = DPI) -> Path:
    """Draw the footer, save (PNG metadata Description = footer), close; return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    add_footer(fig, footer, theme)
    meta = {"Description": footer, "Software": "tactical-platform viz"} if path.suffix == ".png" else None
    fig.savefig(path, dpi=dpi, metadata=meta, facecolor=THEMES[theme]["surface"])
    plt.close(fig)
    return path


def place_labels(ax, xs, ys, texts, fontsize: float = 7.2, color: str | None = None, theme: str = "light") -> list:
    """Label points without overlaps: for each point try a few offsets and keep the first whose box does not
    overlap an earlier label or any point. Axis limits must be final before calling."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    color = color or THEMES[theme]["ink"]
    pts = ax.transData.transform(list(zip(xs, ys)))
    from matplotlib.transforms import Bbox
    taken = [Bbox.from_bounds(px - 3, py - 3, 6, 6) for px, py in pts]
    offsets = [(4, 3, "left"), (4, -10, "left"), (-4, 3, "right"), (-4, -10, "right"), (5, 11, "left"),
               (5, -18, "left"), (-5, 11, "right"), (-5, -18, "right"), (8, 18, "left"), (-8, -25, "right")]
    out = []
    for (x, y, t) in zip(xs, ys, texts):
        chosen = None
        for dx, dy, ha in offsets:
            a = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=fontsize, color=color)
            bb = a.get_window_extent(r)
            inside = ax.bbox.x0 <= bb.x0 and bb.x1 <= ax.bbox.x1 and ax.bbox.y0 <= bb.y0 and bb.y1 <= ax.bbox.y1
            if inside and not any(bb.overlaps(b) for b in taken):
                chosen = a
                taken.append(bb)
                break
            a.remove()
        if chosen is None:
            chosen = ax.annotate(t, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=fontsize, color=color)
            taken.append(chosen.get_window_extent(r))
        out.append(chosen)
    return out


def spread(values, min_gap: float, upper: float | None = None) -> list:
    """Nudge sorted label positions apart by at least min_gap (for labels at line ends), keeping them at or
    below `upper` when given (labels are then pushed down instead of off the top)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + min_gap)
    if upper is not None and pos and pos[-1] > upper:
        pos[-1] = upper
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - min_gap)
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def short_name(name: str) -> str:
    """Surname for labels, keeping particles: 'Virgil van Dijk' -> 'van Dijk', 'Enzo Le Fée' -> 'Le Fée'."""
    parts = str(name).split()
    if len(parts) < 2:
        return str(name)
    out = [parts[-1]]
    for w in reversed(parts[:-1]):
        if w.lower() in ("van", "de", "den", "der", "le", "la", "da", "dos", "di", "von", "el", "al", "ten"):
            out.insert(0, w)
        else:
            break
    return " ".join(out)
