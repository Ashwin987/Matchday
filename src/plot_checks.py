"""Plot corners, goal kicks and shots on a 105 x 68 pitch and flag impossible locations.

Every event is in its own team's frame (attacking left to right, y up = the
team's left), so both teams' corners and shots sit on the right-hand end.
Writes data/checks/{corners,goal_kicks,shots}.png and prints any flags.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "checks"
L, W = 105.0, 68.0
POSTS = (W / 2 - 3.66, W / 2 + 3.66)
SIX = (W / 2 - 9.16, W / 2 + 9.16)        # goal-area width
TEAM_COLOR = {"Man Utd": "#2a78d6", "Aston Villa": "#eb6834"}
INK, MUTED, LINE = "#1f1f1e", "#6b6a63", "#b9b8b0"
SHOT_TYPES = {"SavedShot", "MissedShots", "Goal", "ShotOnPost"}


def draw_pitch(ax):
    kw = dict(fill=False, ec=LINE, lw=1)
    ax.add_patch(Rectangle((0, 0), L, W, **kw))
    ax.plot([L / 2, L / 2], [0, W], color=LINE, lw=1)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, **kw))
    for x0, s in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((x0, W / 2 - 20.16), s * 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((x0, SIX[0]), s * 5.5, SIX[1] - SIX[0], **kw))
        ax.add_patch(Rectangle((x0, POSTS[0]), -s * 1.5, POSTS[1] - POSTS[0], **kw))
        ax.add_patch(Arc((x0 + s * 11, W / 2), 18.3, 18.3, theta1=-53 if s == 1 else 127,
                         theta2=53 if s == 1 else 233, ec=LINE, lw=1))
    ax.set_xlim(-3, L + 3)
    ax.set_ylim(-3, W + 3)
    ax.set_aspect("equal")
    ax.axis("off")


def qset(s):
    return {q["type"] for q in json.loads(s)}


def off_pitch(r, cols=(("x_m", "y_m"), ("end_x_m", "end_y_m"))):
    for cx, cy in cols:
        x, y = r[cx], r[cy]
        if pd.notna(x) and not (0 <= x <= L and 0 <= y <= W):
            return f"{cx}/{cy} off pitch ({x}, {y})"
    return None


def label(r):
    return f"{r.team} {r.minute}:{r.second:02d} {r.player_name} ({r.type})"


def legend(ax, extra=()):
    h = [Line2D([], [], marker="o", ls="", ms=8, mfc=c, mec="white", label=t)
         for t, c in TEAM_COLOR.items()] + list(extra)
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(h),
              frameon=False, labelcolor=INK)


def plot_with_arrows(df, title, path):
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_pitch(ax)
    for _, r in df.iterrows():
        c = TEAM_COLOR[r.team]
        if pd.notna(r.end_x_m):
            ax.annotate("", (r.end_x_m, r.end_y_m), (r.x_m, r.y_m),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, alpha=0.8))
        ax.plot(r.x_m, r.y_m, "o", ms=8, mfc=c, mec="white", mew=2)
    ax.set_title(title, color=INK, loc="left")
    legend(ax)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events.parquet")
    q = ev.qualifiers.map(qset)
    OUT.mkdir(parents=True, exist_ok=True)
    flags = []

    corners = ev[(ev.type == "Pass") & q.map(lambda s: "CornerTaken" in s)]
    for _, r in corners.iterrows():
        f = off_pitch(r)
        if f:
            flags.append(f"corner {label(r)}: {f}")
        elif not (r.x_m >= L - 2 and (r.y_m <= 2 or r.y_m >= W - 2)):
            flags.append(f"corner {label(r)}: taken at ({r.x_m}, {r.y_m}), not at an attacking corner flag")
    plot_with_arrows(corners, f"Corners taken (n={len(corners)}), start -> end", OUT / "corners.png")

    gks = ev[(ev.type == "Pass") & q.map(lambda s: "GoalKick" in s)]
    for _, r in gks.iterrows():
        f = off_pitch(r)
        if f:
            flags.append(f"goal kick {label(r)}: {f}")
        elif not (r.x_m <= 5.5 + 0.5 and SIX[0] - 0.5 <= r.y_m <= SIX[1] + 0.5):
            flags.append(f"goal kick {label(r)}: taken at ({r.x_m}, {r.y_m}), outside own goal area")
    plot_with_arrows(gks, f"Goal kicks (n={len(gks)}), start -> end", OUT / "goal_kicks.png")

    shots = ev[ev.type.isin(SHOT_TYPES)]
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_pitch(ax)
    for _, r in shots.iterrows():
        c, goal = TEAM_COLOR[r.team], r.type == "Goal"
        if pd.notna(r.blocked_x):
            ax.plot([r.x_m, r.blocked_x], [r.y_m, r.blocked_y], color=c, lw=1, alpha=0.6)
            ax.plot(r.blocked_x, r.blocked_y, "x", ms=6, color=c)
        ax.plot(r.x_m, r.y_m, "*" if goal else "o", ms=16 if goal else 8, mfc=c, mec="white", mew=1.5)
        f = off_pitch(r, (("x_m", "y_m"), ("blocked_x", "blocked_y")))
        if f:
            flags.append(f"shot {label(r)}: {f}")
        if r.x_m < L / 2:
            flags.append(f"shot {label(r)}: taken in own half at x={r.x_m}")
        if pd.notna(r.blocked_x) and r.blocked_x < r.x_m:
            flags.append(f"shot {label(r)}: blocked behind the shooter ({r.blocked_x} < {r.x_m})")
        if goal and pd.notna(r.goal_mouth_y) and not POSTS[0] <= r.goal_mouth_y <= POSTS[1]:
            flags.append(f"shot {label(r)}: goal but goal_mouth_y={r.goal_mouth_y} is outside the posts")
    ax.set_title(f"Shots (n={len(shots)}): star = goal, x = block point", color=INK, loc="left")
    legend(ax, [Line2D([], [], marker="*", ls="", ms=12, mfc=MUTED, mec="white", label="Goal"),
                Line2D([], [], marker="x", ls="", ms=7, color=MUTED, label="Blocked at")])
    fig.savefig(OUT / "shots.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"corners {len(corners)}, goal kicks {len(gks)}, shots {len(shots)} -> {OUT}")
    print("impossible/suspicious locations:" if flags else "no impossible locations found")
    for f in flags:
        print("  " + f)


if __name__ == "__main__":
    main()
