"""Proposed redraw of Figure 2 (evidence map). Usage: python -I make_evidence_map.py

One square per validation case; dark squares report a numerical response error. Reads extraction/Data extraction.xlsx and writes
evidence_map_proposed.png and .pdf beside this script. Fails if a label does not fit or the totals differ from the manuscript.
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INK, SECOND, RULE = "#0b0b0b", "#52514e", "#c9c8c1"
WITH, WITHOUT, BAND, MARK = "#1d5ea8", "#d3d2cb", "#e8e7e1", "#e9f1fc"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.dpi": 300})

TYPES = [("Restoring force", "Restoring\nforce"), ("Reduced dynamics", "Reduced\ndynamics"), ("Direct response", "Direct\nresponse"),
         ("Design-dependent operator", "Design-dependent\noperator")]
GROUPS = [("New load", [("New load history (static training)", "New load history\n(static training)"),
                        ("New load history (dynamic training)", "New load history\n(dynamic training)"), ("New load level", "New load level")]),
          ("Design", [("New design parameter", "New design parameter")]),
          ("Initial state", [("New initial condition", "New initial condition"),
                             ("New initial amplitude, same direction", "New initial amplitude,\nsame direction"),
                             ("New modal mixture", "New modal mixture")]),
          ("Other", [("Forcing added to unforced model", "Forcing added to\nunforced model"), ("Unknown", "Unknown"),
                     ("None (fitting data reconstructed)", "None (fitting data\nreconstructed)")])]

book = openpyxl.load_workbook(ROOT / "extraction" / "Data extraction.xlsx", read_only=True, data_only=True)
rows_iter = book["Experiments"].iter_rows(values_only=True)
head = list(next(rows_iter))
data = [dict(zip(head, r)) for r in rows_iter if any(v is not None for v in r)]
error = lambda r: r["Trajectory error"] != "No counted numerical response error"
studies = lambda rs: len({r["No."] for r in rs})
keys = [k for _, g in GROUPS for k, _ in g]
assert {r["Held-out variable"] for r in data} == set(keys) and {r["Learned target"] for r in data} == {t for t, _ in TYPES}
assert (len(data), studies(data), sum(map(error, data)), studies([r for r in data if error(r)])) == (156, 66, 69, 29)

# ---------------------------------------------------------------- geometry, inches
SIZE = 7.2
STRIP, LABEL, CELL, TOTAL = 0.22, 1.42, 1.08, 0.82
PER_ROW, PITCH, SIDE = 14, 0.064, 0.052
WIDTH = STRIP + LABEL + CELL * len(TYPES) + TOTAL
LEGEND, HEADER, GROUP_GAP, FOOT = 0.27, 0.46, 0.05, 0.46


def row_height(key):
    most = max(len([r for r in data if r["Held-out variable"] == key and r["Learned target"] == t]) for t, _ in TYPES)
    return max(0.40, 0.17 + math.ceil(most / PER_ROW) * PITCH + 0.09)


HEIGHT = LEGEND + HEADER + sum(row_height(k) for k in keys) + GROUP_GAP * (len(GROUPS) - 1) + FOOT + 0.02
fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, WIDTH)
ax.set_ylim(HEIGHT, 0)
ax.axis("off")
placed = []


def text(x, y, s, size=SIZE, colour=INK, bold=False, ha="center", va="center", bounds=None, **kw):
    t = ax.text(x, y, s, fontsize=size, color=colour, fontweight="bold" if bold else "normal", ha=ha, va=va, linespacing=1.15, zorder=3, **kw)
    if bounds:
        placed.append((t, bounds))
    return t


def square(x, y, filled):
    ax.add_patch(Rectangle((x, y), SIDE, SIDE, facecolor=WITH if filled else WITHOUT, edgecolor="none", zorder=2))


left = STRIP + LABEL
text(STRIP + 0.04, 0.121, "One square = one validation case:", ha="left", bounds=(STRIP, 0.03, 2.4, 0.19))
square(STRIP + 2.50, 0.095, True)
text(STRIP + 2.60, 0.121, "numerical response error reported", ha="left", bounds=(STRIP + 2.55, 0.03, 2.35, 0.19))
square(STRIP + 5.05, 0.095, False)
text(STRIP + 5.15, 0.121, "not reported", ha="left", bounds=(STRIP + 5.10, 0.03, WIDTH - STRIP - 5.10, 0.19))

top = LEGEND
for j, (_, name) in enumerate(TYPES):
    x = left + j * CELL
    text(x + CELL / 2, top + HEADER / 2, name, bold=True, bounds=(x, top, CELL, HEADER))
tx = left + len(TYPES) * CELL
text(tx + TOTAL / 2, top + HEADER / 2, "All learned\nquantities", bold=True, bounds=(tx, top, TOTAL, HEADER))
text(STRIP + 0.04, top + HEADER / 2, "Held-out variable", bold=True, ha="left", bounds=(STRIP, top, LABEL, HEADER))
y = top + HEADER
ax.plot([0, WIDTH], [y, y], color=INK, linewidth=0.9)

for g, (group, members) in enumerate(GROUPS):
    if g:
        y += GROUP_GAP
    start = y
    for n, (key, name) in enumerate(members):
        h = row_height(key)
        if key == "New modal mixture":
            ax.add_patch(Rectangle((STRIP, y), WIDTH - STRIP, h, facecolor=MARK, edgecolor="none", zorder=0))
        if n:
            ax.plot([STRIP, WIDTH], [y, y], color=RULE, linewidth=0.5, zorder=1)
        text(STRIP + 0.04, y + h / 2, name, ha="left", bounds=(STRIP, y, LABEL, h))
        in_row = [r for r in data if r["Held-out variable"] == key]
        for j, (t, _) in enumerate(TYPES):
            x = left + j * CELL
            cell = sorted([r for r in in_row if r["Learned target"] == t], key=lambda r: not error(r))
            if not cell:
                text(x + CELL / 2, y + h / 2, "–", colour=RULE)
                continue
            inner = x + (CELL - PER_ROW * PITCH) / 2
            lines = math.ceil(len(cell) / PER_ROW)
            block = 0.15 + lines * PITCH
            first = y + (h - block) / 2
            got = sum(map(error, cell))
            text(inner, first + 0.062, f"{got} of {len(cell)} ({studies(cell)})", ha="left", size=6.8, bounds=(x, y, CELL, h))
            for k, r in enumerate(cell):
                square(inner + (k % PER_ROW) * PITCH, first + 0.15 + (k // PER_ROW) * PITCH, error(r))
        got = sum(map(error, in_row))
        text(tx + TOTAL / 2, y + h / 2, f"{got} of {len(in_row)} ({studies(in_row)})", bounds=(tx, y, TOTAL, h))
        y += h
    ax.add_patch(Rectangle((0, start + 0.01), STRIP - 0.04, y - start - 0.02, facecolor=BAND, edgecolor="none"))
    text((STRIP - 0.04) / 2, (start + y) / 2, group, rotation=90, colour=SECOND, bold=True, size=6.4,
         bounds=(0, start, STRIP, y - start))

ax.plot([0, WIDTH], [y + 0.02, y + 0.02], color=INK, linewidth=0.9)
text(STRIP + 0.04, y + 0.02 + FOOT / 2, "All held-out\nvariables", bold=True, ha="left", bounds=(STRIP, y, LABEL, FOOT))
for j, (t, _) in enumerate(TYPES + [(None, None)]):
    x, w = (left + j * CELL, CELL) if t else (tx, TOTAL)
    column = [r for r in data if r["Learned target"] == t] if t else data
    text(x + w / 2, y + 0.16, f"{sum(map(error, column))} of {len(column)}", bold=True, size=7.8, bounds=(x, y, w, FOOT))
    text(x + w / 2, y + 0.33, f"{studies(column)} studies", colour=SECOND, size=6.6, bounds=(x, y, w, FOOT))

fig.canvas.draw()
renderer, to_data = fig.canvas.get_renderer(), ax.transData.inverted()
overflow = []
for label, (x, y0, w, h) in placed:
    bb = label.get_window_extent(renderer)
    (a, b), (c, d) = to_data.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    if a < x - 0.004 or c > x + w + 0.004 or min(b, d) < y0 - 0.006 or max(b, d) > y0 + h + 0.006:
        overflow.append((label.get_text(), round(c - a, 2), round(abs(d - b), 2), round(w, 2), round(h, 2)))
assert not overflow, overflow
for suffix in ("png", "pdf"):
    fig.savefig(HERE / f"evidence_map_proposed.{suffix}", facecolor="white")
print(f"written; {len(placed)} labels fit; size {WIDTH:.2f} x {HEIGHT:.2f} in")
