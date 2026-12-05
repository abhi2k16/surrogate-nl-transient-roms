"""Proposed redraw of Figure 3 (fixed-level modal-mixture test). Usage: python -I make_mixture_figure.py

A schematic: no simulation results. Writes mixture_test_proposed.png and .pdf beside this script. Fails if the geometry
contradicts the legend or if any two labels overlap.
"""
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
INK, SECOND, RULE = "#0b0b0b", "#52514e", "#c9c8c1"
TRAIN, NEW, SAME, LEVEL = "#1d5ea8", "#d9581f", "#6f6e68", "#8d8c86"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "savefig.dpi": 300})

# ---------------------------------------------------------------- states in the two-mode plane: (angle in degrees, radius)
POINTS = {"A": (18, 1.0), "B": (50, 1.0), "C": (34, 1.0), "D": (70, 1.0), "E": (-34, 1.0), "A′": (18, 1.32), "−B": (230, 1.0)}
xy = {k: np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a))]) for k, (a, r) in POINTS.items()}
box_x, box_y = max(abs(xy[k][0]) for k in "AB"), max(abs(xy[k][1]) for k in "AB")
inside = lambda k: abs(xy[k][0]) <= box_x + 1e-9 and abs(xy[k][1]) <= box_y + 1e-9
assert inside("C") and inside("E") and not inside("D") and not inside("A′")
new_mixture = lambda a: all(abs(a[0] * b[1] - a[1] * b[0]) > 1e-9 for b in (xy["A"], xy["B"]))
assert all(new_mixture(xy[k]) for k in "CDE") and not new_mixture(xy["A′"]) and not new_mixture(xy["−B"])

W, H = 6.70, 6.30
fig = plt.figure(figsize=(W, H))


def axes(left, top, width, height):
    ax = fig.add_axes((left / W, 1 - (top + height) / H, width / W, height / H))
    ax.axis("off")
    return ax


# ---------------------------------------------------------------- (a) mixtures at a fixed level
fig.text(0.08 / W, 1 - 0.14 / H, "(a)  New mixtures at a fixed level, released from rest", fontsize=8.4, fontweight="bold", va="center")
a = axes(0.12, 0.30, 4.10, 3.42)
a.set_xlim(-1.38, 1.86)
a.set_ylim(-1.30, 1.40)
a.set_aspect("equal")
for (x0, y0, x1, y1) in ((-1.30, 0, 1.55, 0), (0, -1.18, 0, 1.24)):
    a.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.7, shrinkA=0, shrinkB=0, mutation_scale=8))
a.text(1.58, 0, "mode 1", ha="left", va="center")
a.text(0, 1.31, "mode 2", ha="center", va="center")
a.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=LEVEL, linewidth=1.1, linestyle=(0, (5, 3))))
a.add_patch(Rectangle((-box_x, -box_y), 2 * box_x, 2 * box_y, fill=False, edgecolor=TRAIN, linewidth=0.9, linestyle=(0, (1, 2))))
for k in ("A", "B", "C", "D", "E", "−B"):
    a.plot([0, xy[k][0]], [0, xy[k][1]], color=RULE, linewidth=0.6, zorder=1)
a.plot([xy["A"][0], xy["A′"][0]], [xy["A"][1], xy["A′"][1]], color=SAME, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
for k, p in xy.items():
    if k in "AB":
        a.plot(*p, "o", color=TRAIN, markersize=8, zorder=3)
    elif k in "CDE":
        a.plot(*p, "D", color=NEW, markersize=7, zorder=3)
    else:
        a.plot(*p, "o", markerfacecolor="white", markeredgecolor=SAME, markeredgewidth=1.3, markersize=7.5, zorder=3)
LABELS = {"A": ((1.04, 0.22), "left", TRAIN, "A"), "B": ((0.70, 0.86), "left", TRAIN, "B"), "C": ((0.93, 0.62), "left", NEW, "C  new ratio"),
          "D": ((0.30, 1.07), "left", NEW, "D  new ratio,\noutside the range"), "E": ((0.93, -0.62), "left", NEW, "E  new relative\n     sign"),
          "A′": ((1.34, 0.28), "left", SAME, "A′  level\nchange only"), "−B": ((-0.72, -0.92), "right", SAME, "−B  all signs\nreversed")}
for k, (pos, align, colour, s) in LABELS.items():
    a.text(*pos, s, ha=align, va="center", color=colour, fontweight="bold", fontsize=7.4, linespacing=1.2)
a.annotate("level $E_0$", xy=(np.cos(np.radians(128)), np.sin(np.radians(128))), xytext=(-1.20, 1.10), color=SECOND, ha="center", va="center",
           arrowprops=dict(arrowstyle="-", color=LEVEL, linewidth=0.7))
a.annotate("\u00b1 largest training\nvalue, each coordinate", xy=(0.42, -box_y), xytext=(0.74, -1.16), color=TRAIN, ha="center", va="center",
           arrowprops=dict(arrowstyle="-", color=TRAIN, linewidth=0.7, connectionstyle="arc3,rad=0.2"))
handles = [Line2D([], [], marker="o", linestyle="none", color=TRAIN, markersize=7, label="training mixture"),
           Line2D([], [], marker="D", linestyle="none", color=NEW, markersize=6.5, label="held-out new mixture"),
           Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=SAME, markeredgewidth=1.2, markersize=7,
                  label="not a new mixture")]
fig.legend(handles=handles, loc="center", bbox_to_anchor=(2.17 / W, 1 - 3.84 / H), ncol=3, frameon=False, fontsize=7.4, handletextpad=0.3,
           columnspacing=1.2)
fig.text(2.17 / W, 1 - 4.07 / H, "axes:  $\\sqrt{\\lambda_i}\\,q_i(0)\\,/\\sqrt{2E_0}$,  mass-normalized modal coordinates", ha="center", va="center",
         color=SECOND, fontsize=7.0)

# ---------------------------------------------------------------- (b) a new relative phase
fig.text(4.50 / W, 1 - 0.14 / H, "(b)  New relative phase", fontsize=8.4, fontweight="bold", va="center")
fig.text(5.55 / W, 1 - 0.36 / H, "modal energy shares and level of B", ha="center", va="center", color=SECOND, fontsize=7.0)
for n, (mode, radius, angle, note) in enumerate((("mode 1", abs(xy["B"][0]), 0, "unchanged"), ("mode 2", abs(xy["B"][1]), 65, "starts with velocity"))):
    top = 0.50 + n * 1.62
    b = axes(4.58, top, 1.95, 1.50)
    b.set_xlim(-1.25, 1.25)
    b.set_ylim(-0.82, 1.17)
    b.set_aspect("equal")
    b.plot([-0.92, 0.92], [0, 0], color=INK, linewidth=0.6)
    b.plot([0, 0], [-0.80, 0.86], color=INK, linewidth=0.6)
    b.add_patch(Circle((0, 0), radius, fill=False, edgecolor=LEVEL, linewidth=0.8, linestyle=(0, (3, 2))))
    tip = radius * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    b.annotate("", xy=(radius, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TRAIN, linewidth=2.2, shrinkA=0, shrinkB=0, mutation_scale=10))
    b.annotate("", xy=tuple(tip), xytext=(0, 0), zorder=4,
               arrowprops=dict(arrowstyle="-|>", color=NEW, linewidth=1.2, linestyle=(0, (3, 1.5)), shrinkA=0, shrinkB=0, mutation_scale=9))
    if angle:
        b.add_patch(Arc((0, 0), 0.55, 0.55, theta1=0, theta2=angle, color=NEW, linewidth=0.9))
        b.text(0.38, 0.19, "$\\varphi$", color=NEW, ha="center", va="center", fontsize=8.5)
    b.text(0, 1.09, f"{mode}: {note}", ha="center", va="center", fontsize=7.2, fontweight="bold")
    b.text(0.96, -0.10, "$q_i$", ha="left", va="top", fontsize=7.6)
    b.text(0.06, 0.90, "$\\dot{q}_i/\\omega_i$", ha="left", va="center", fontsize=7.4)
fig.text(5.55 / W, 1 - 3.84 / H, "blue: B, released from rest\norange: held-out start", ha="center", va="center", fontsize=7.0, color=SECOND,
         linespacing=1.4)
fig.text(5.55 / W, 1 - 4.17 / H, "report initial velocities", ha="center", va="center", fontsize=7.0, color=INK, fontweight="bold")

# ---------------------------------------------------------------- (c) order of the seven steps
fig.text(0.08 / W, 1 - 4.48 / H, "(c)  Order of the protocol steps", fontsize=8.4, fontweight="bold", va="center")
c = axes(0.0, 4.62, W, 1.62)
c.set_xlim(0, W)
c.set_ylim(1.62, 0)
STAGES = [("Define", ["1  Prescribe modal\ncontributions; state\nthe normalization", "2  Train on a\ndocumented set\nof mixtures"]),
          ("Hold out", ["3  New ratios, signs\nor phases in the\nsame modes", "4  Fix the overall\nlevel; state how\nit is measured"]),
          ("Freeze", ["5  Fix all settings\nbefore held-out\nresponses are\nexamined"]),
          ("Report", ["6  An error for each\nparticipating mode,\nbeside any aggregate", "7  Distance from the\ntraining range, every\ncoordinate and velocity"])]
box_w, gap, left = 1.45, 0.24, 0.09
for n, (name, steps) in enumerate(STAGES):
    x = left + n * (box_w + gap)
    frozen = name == "Freeze"
    c.add_patch(FancyBboxPatch((x, 0.02), box_w, 1.52, boxstyle="round,pad=0,rounding_size=0.06", linewidth=1.8 if frozen else 0.8,
                               edgecolor=INK if frozen else LEVEL, facecolor="#f3f2ee" if frozen else "white"))
    c.add_patch(Rectangle((x + 0.06, 0.09), box_w - 0.12, 0.23, facecolor=INK if frozen else "#e8e7e1", edgecolor="none"))
    c.text(x + box_w / 2, 0.205, name, ha="center", va="center", fontsize=7.8, fontweight="bold", color="white" if frozen else INK)
    centres = [0.92] if len(steps) == 1 else [0.68, 1.21]
    for y, s in zip(centres, steps):
        c.text(x + box_w / 2, y, s, ha="center", va="center", fontsize=7.0, linespacing=1.25)
    if n:
        c.annotate("", xy=(x - 0.015, 0.78), xytext=(x - gap + 0.015, 0.78),
                   arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))

# ---------------------------------------------------------------- checks: no two labels overlap, none leaves the page
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
clash = [(s, u) for (s, p), (u, q) in combinations(boxes, 2) if min(p.x1, q.x1) - max(p.x0, q.x0) > 1 and min(p.y1, q.y1) - max(p.y0, q.y0) > 1]
outside = [s for s, p in boxes if p.x0 < 0 or p.y0 < 0 or p.x1 > fig.bbox.x1 + 1 or p.y1 > fig.bbox.y1 + 1]
assert not clash and not outside, {"overlap": clash, "outside": outside}
for suffix in ("png", "pdf"):
    fig.savefig(HERE / f"mixture_test_proposed.{suffix}", facecolor="white")
print(f"written; {len(boxes)} labels, no overlaps; size {W:.2f} x {H:.2f} in")
