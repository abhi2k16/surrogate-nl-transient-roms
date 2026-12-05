"""Proposed redraw of Figure 1 (study selection). Usage: python -I make_study_selection.py

Writes study_selection_proposed.png and .pdf beside this script. Counts are those of Table 1, Sections 2.3-2.5 and the project
screening records; their arithmetic is asserted below. Fails if any label does not fit inside its box.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
INK, SECOND, EDGE = "#0b0b0b", "#52514e", "#6f6e68"
SIDE_FILL, SIDE_EDGE, BAND = "#f3f2ee", "#bdbcb4", "#e8e7e1"
IN_FILL, IN_EDGE, SUM_FILL = "#e3eefc", "#2a6fc4", "#17508f"
SIZE, LINE, PAD = 7.2, 7.2 * 1.38 / 72, 0.075   # points, inches, inches
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.dpi": 300})

# ---------------------------------------------------------------- counts and their arithmetic
assert 1090 - 1034 == 56 and 1034 - 1024 == 10 and 1090 - 1024 == 66
assert 28 + 194 + 69 + 733 == 1024 and 28 + 194 == 222 and 733 + (69 - 1) == 801 and 1024 - 801 == 223
assert 223 - 122 == 101 and 28 + 6 + 5 + 1 + 1 == 41 and 7 + 6 + 2 + 1 == 16 and 101 - 41 - 16 == 44
assert 1961 + 261 - 7 + 1 == 2216 and 112 + 1413 == 1525 and 2216 - 1525 == 691 and 691 - 2 == 689
assert 91 + 359 == 450 and 689 - 450 == 239 and 239 - (199 + 4 + 2 + 8 + 2) == 24
assert 43 + 23 == 66 and 105 + 51 == 156

# x position and width of each column, inches
COL = {"Lm": (0.30, 1.52), "Ls": (1.92, 1.40), "Rm": (3.52, 1.64), "Rs": (5.26, 1.44)}
WIDTH = 6.72
B = chr(1)   # marks a bold line

ROWS = [
    ("Identification",
     [B + "1,090 entries from", B + "3 queries", "1,034 unique identifiers", "", B + "1,024 unique records"],
     [B + "66 duplicate entries", B + "removed", "56 repeated identifiers", "10 further listings of", "the same publications"],
     ["Citation tracing 1,961", "(from 44 included records", "and 6 pilot studies)", "NASA report server 261", "Pilot study added 1", "", B + "2,216 records"],
     [B + "7 records found by", B + "both supplementary", B + "methods"]),
    ("Screening",
     [B + "Records screened by", B + "title and abstract: 1,024"],
     [B + "Not selected for", B + "retrieval: 801", "Excluded 733", "Kept separate 68"],
     [B + "Records screened by", B + "title and abstract: 2,216"],
     [B + "Not selected for", B + "retrieval: 1,525", "Excluded 1,413", "Kept separate 112"]),
    ("Retrieval",
     [B + "223 reports sought", "222 classified Include", "or Unsure; 1 sought", "by name*"],
     [B + "Not retrieved: 122"],
     ["691 records selected;", "removed: 1 second listing,", "1 retracted record", "", B + "689 reports sought"],
     [B + "Not retrieved: 450", "Open link found, no copy", "  retrieved 91", "No open link found 359"]),
    ("Eligibility",
     [B + "101 reports", B + "assessed for eligibility"],
     [B + "Excluded: 41", B + "Kept separate: 16"],
     [B + "239 reports", B + "assessed for eligibility"],
     [B + "Excluded: 199", B + "Kept separate: 4", B + "Outside core map: 2", B + "Unresolved: 10", "  Unclear 8", "  Full text needed to", "  determine eligibility 2"]),
    ("Included",
     [B + "44 records", B + "43 studies", B + "105 validation cases"], None,
     [B + "24 records", B + "23 studies", B + "51 validation cases"], None),
]
GAP, HEAD, FINAL = 0.20, 0.30, 0.52
heights = [max(0.70, max(len(x) for x in row[1:] if x) * LINE + 2 * PAD) for row in ROWS]
HEIGHT = HEAD + sum(heights) + GAP * len(ROWS) + FINAL + 0.04

fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, WIDTH)
ax.set_ylim(HEIGHT, 0)
ax.axis("off")
placed = []


def box(x, y, w, h, lines, fill="white", edge=EDGE, colour=INK, centre=True, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.045", linewidth=lw, edgecolor=edge, facecolor=fill, zorder=2))
    first = y + h / 2 - (len(lines) - 1) * LINE / 2
    for i, text in enumerate(lines):
        bold = text.startswith(B)
        label = ax.text(x + w / 2 if centre else x + 0.075, first + i * LINE, text.lstrip(B), ha="center" if centre else "left", va="center",
                        fontsize=SIZE, color=colour, fontweight="bold" if bold else "normal", zorder=3)
        if text:
            placed.append((label, x, y, w, h))


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=EDGE, linewidth=0.8, shrinkA=0, shrinkB=0, mutation_scale=8))


for key, title in (("L", "Scopus search"), ("R", "Supplementary searches")):
    left, right = COL[key + "m"][0], COL[key + "s"][0] + COL[key + "s"][1]
    ax.text((left + right) / 2, 0.11, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
    ax.plot([left, right], [0.22, 0.22], color=INK, linewidth=0.9)

y = HEAD
previous = {}
for n, (stage, left, left_side, right, right_side) in enumerate(ROWS):
    h = heights[n]
    ax.add_patch(Rectangle((0.0, y), 0.19, h, facecolor=BAND, edgecolor="none"))
    ax.text(0.095, y + h / 2, stage, rotation=90, ha="center", va="center", fontsize=6.8 if h < 0.75 else 7.4, color=SECOND, fontweight="bold")
    included = stage == "Included"
    for key, main, side in (("L", left, left_side), ("R", right, right_side)):
        x, w = COL[key + "m"]
        box(x, y, w, h, main, fill=IN_FILL if included else "white", edge=IN_EDGE if included else EDGE, lw=1.1 if included else 0.8)
        if side:
            sx, sw = COL[key + "s"]
            sh = len(side) * LINE + 2 * PAD
            top = y + (h - sh) / 2
            box(sx, top, sw, sh, side, fill=SIDE_FILL, edge=SIDE_EDGE, centre=False)
            arrow(x + w, y + h / 2, sx, y + h / 2)
        if key in previous:
            arrow(x + w / 2, previous[key], x + w / 2, y)
        previous[key] = y + h
    y += h + GAP

# the synthesis box spans exactly the two "Included" boxes, and each route drops straight into it
fx = COL["Lm"][0]
fw = COL["Rm"][0] + COL["Rm"][1] - fx
for key in ("L", "R"):
    x, w = COL[key + "m"]
    arrow(x + w / 2, previous[key], x + w / 2, y)
ax.add_patch(FancyBboxPatch((fx, y), fw, FINAL, boxstyle="round,pad=0,rounding_size=0.06", linewidth=0, facecolor=SUM_FILL, zorder=2))
for dy, text, size in ((0.17, "Synthesis", 8.0), (0.36, "66 studies  ·  156 validation cases", 9.6)):
    label = ax.text(fx + fw / 2, y + dy, text, ha="center", va="center", fontsize=size, color="white", fontweight="bold", zorder=3)
    placed.append((label, fx, y, fw, FINAL))

fig.canvas.draw()
renderer, to_data = fig.canvas.get_renderer(), ax.transData.inverted()
overflow = []
for label, x, y0, w, h in placed:
    bb = label.get_window_extent(renderer)
    (a, b), (c, d) = to_data.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    if a < x + 0.02 or c > x + w - 0.02 or min(b, d) < y0 - 0.005 or max(b, d) > y0 + h + 0.005:
        overflow.append((label.get_text(), round(c - a, 2), w))
assert not overflow, overflow
for suffix in ("png", "pdf"):
    fig.savefig(HERE / f"study_selection_proposed.{suffix}", facecolor="white")
print(f"written; {len(placed)} labels fit; size {WIDTH:.2f} x {HEIGHT:.2f} in")
