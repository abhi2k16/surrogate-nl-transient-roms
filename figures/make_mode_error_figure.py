"""Proposed redraw of Figure 5 (mode error in the free-response cases, large budget). Usage: python -I make_mode_error_figure.py

Reads benchmarks/mixture-benchmark/results/stage2/correction/merged/results.json and writes mode_error_proposed.png and .pdf
beside this script. Symbols are medians over replicates, bars their range, and the grey band marks values at or below the change in
the reference's mode history when its time step is halved. Fails if the data disagree with the text or if two labels overlap.
"""
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INK, SECOND, GRID = "#191919", "#52514e", "#dddcd6"
BAND, EDGE = "#dcdbd4", "#8d8c86"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "savefig.dpi": 300,
                     "axes.linewidth": 0.6})

MODES = (1, 3, 5)
CASES = [("T1", "new ratio,\nbetween"), ("T2", "new ratio,\noutside"), ("T3", "mode 3\nsign\nreversed"), ("T4", "new\nphase"),
         ("T5a", "T1 at\n0.5 $E_0$"), ("T5b", "T1 at\n1.5 $E_0$"), ("T6", "mode 5\nstarts\nnonzero")]
MODELS = [("M0", "M0_none", "#9c9c9c", "X", "linear modes"), ("M1", "M1_large", "#257de0", "o", "implicit condensation"),
          ("M2", "M2_large", "#f47230", "s", "enforced displacement"), ("M3", "M3_large", "#00b894", "^", "polynomial regression"),
          ("M4", "M4_large", "#191919", "D", "operator inference")]

data = json.loads((ROOT / "benchmarks" / "mixture-benchmark" / "results" / "stage2" / "correction" / "merged" / "results.json")
                  .read_text(encoding="utf-8"))["cases"]
stats = lambda case, group, i: data[case]["groups"][group]["measures"]["history"][i]
delta = lambda case, i: data[case]["reference_change"]["history"][i]

# ---------------------------------------------------------------- checks against the manuscript
below = [(m, c, i) for m, g, *_ in MODELS for c, _ in CASES for i in range(3)
         if math.isfinite(stats(c, g, i)["median"]) and stats(c, g, i)["median"] < delta(c, i)]
assert {m for m, _, _ in below} == {"M3"} and len(below) == 18, below          # every completed large-budget M3 median, nothing else
assert sum(stats(c, f"M3_{b}", i)["median"] < delta(c, i) for b in ("small", "large") for c, _ in CASES[:-1] for i in range(3)) == 35   # Table 9
failed = data["T6"]["groups"]["M3_large"]
assert len(failed["failures"]) == failed["replicates"] == 5
for name, expected in (("M0", ("23.7", "104")), ("M1", ("0.19", "2.4")), ("M2", ("0.0029", "1.5")), ("M3", ("0.00009", "0.016")), ("M4", ("0.030", "1.8"))):
    groups = ["M0_none"] if name == "M0" else [f"{name}_small", f"{name}_large"]
    values = [stats(c, g, i)["median"] for g in groups for c, _ in CASES[:-1] for i in range(3)]
    for got, text in ((min(values), expected[0]), (max(values), expected[1])):  # Table 9, T1-T5b
        unit = 10.0 ** -len(text.split(".")[1]) if "." in text else 1.0
        assert abs(got - float(text)) <= 0.5 * unit + 1e-12, (name, got, text)

# ---------------------------------------------------------------- drawing
W, H = 6.70, 6.98
LEFT, RIGHT, PANEL, GAP, TOP = 0.62, 0.06, 1.60, 0.22, 0.94
X = [0, 1, 2, 3, 4, 5, 6.3]                                                    # T6 is set apart
XLIM = (-0.5, 6.8)
YLIM = (3e-5, 4e2)
fig = plt.figure(figsize=(W, H))
axes = []
for n, mode in enumerate(MODES):
    ax = fig.add_axes((LEFT / W, 1 - (TOP + n * (PANEL + GAP) + PANEL) / H, (W - LEFT - RIGHT) / W, PANEL / H))
    axes.append(ax)
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.set_xlim(*XLIM)
    ticks = [10.0 ** k for k in range(-4, 3)]
    ax.set_yticks(ticks, ["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.tick_params(axis="y", length=2.5, labelsize=7.0)
    ax.tick_params(axis="x", length=0)
    ax.set_xticks([])
    ax.spines[["top", "right"]].set_visible(False)
    for y in ticks:
        ax.axhline(y, color=GRID, linewidth=0.5, zorder=0)
    ax.axvline(5.65, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(-0.43, YLIM[1] * 1.25, f"Mode {mode}", ha="left", va="bottom", fontsize=8.4, fontweight="bold", zorder=4)
    for (case, _), x in zip(CASES, X):
        d = delta(case, n)
        ax.add_patch(Rectangle((x - 0.45, YLIM[0]), 0.90, d - YLIM[0], facecolor=BAND, edgecolor="none", zorder=0.5))
        ax.plot([x - 0.45, x + 0.45], [d, d], color=EDGE, linewidth=0.9, zorder=1)
        for k, (name, group, colour, marker, _) in enumerate(MODELS):
            s = stats(case, group, n)
            xk = x + (k - 2) * 0.17
            if not math.isfinite(s["median"]):
                assert (name, case) == ("M3", "T6")
                continue
            assert YLIM[0] < s["min"] <= s["median"] <= s["max"] < YLIM[1]
            if name != "M0":
                ax.plot([xk, xk], [s["min"], s["max"]], color=colour, linewidth=1.1, zorder=2, solid_capstyle="butt")
                for end in (s["min"], s["max"]):
                    ax.plot([xk - 0.05, xk + 0.05], [end, end], color=colour, linewidth=0.9, zorder=2)
            hollow = s["median"] < d
            ax.plot(xk, s["median"], marker=marker, linestyle="none", markersize=5.4 if marker != "D" else 4.8, zorder=3,
                    markerfacecolor="white" if hollow else colour, markeredgecolor=colour, markeredgewidth=1.2 if hollow else 0.6)
    ax.text(X[-1], 2.5e-3, "M3 failed\n(all 5 fits)", ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.2)

fig.text(0.13 / W, 1 - (TOP + 1.5 * PANEL + GAP) / H, "Mode error, % of the mode's own peak (log scale)", rotation=90, ha="center", va="center",
         fontsize=7.8)

# column labels under the last panel
base = TOP + 3 * PANEL + 2 * GAP
to_fig = lambda x: (LEFT + (x - XLIM[0]) / (XLIM[1] - XLIM[0]) * (W - LEFT - RIGHT)) / W
for (case, note), x in zip(CASES, X):
    fig.text(to_fig(x), 1 - (base + 0.12) / H, case, ha="center", va="center", fontsize=8.2, fontweight="bold")
    fig.text(to_fig(x), 1 - (base + 0.22) / H, note, ha="center", va="top", fontsize=6.7, color=SECOND, linespacing=1.15)

# group headers above the first panel
head = TOP - 0.27
fig.text(to_fig(2.5), 1 - head / H, "Inside or near the training range (reach up to 1.6)", ha="center", va="center", fontsize=7.4, fontweight="bold")
fig.text(to_fig(X[-1]) - 0.008, 1 - (head - 0.11) / H, "Far beyond", ha="center", va="center", fontsize=7.4, fontweight="bold")
fig.text(to_fig(X[-1]) - 0.008, 1 - head / H, "reach 7.4–28.7", ha="center", va="center", fontsize=6.7)

# legends
models = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=5.4, label=f"{n}  {text}") for n, _, c, m, text in MODELS]
fig.legend(handles=models, loc="upper left", bbox_to_anchor=(0.30 / W, 1 - 0.01 / H), ncol=3, frameon=False, fontsize=7.2, handletextpad=0.2,
           columnspacing=1.3, borderaxespad=0.0)
marks = [Patch(facecolor=BAND, edgecolor=EDGE, linewidth=0.9, label="at or below the reference's time-step change Δ"),
         Line2D([], [], marker="^", linestyle="none", markerfacecolor="white", markeredgecolor=SECOND, markeredgewidth=1.2, markersize=5.4,
                label="open symbol: median below Δ")]
fig.legend(handles=marks, loc="upper left", bbox_to_anchor=(0.30 / W, 1 - 0.36 / H), ncol=2, frameon=False, fontsize=7.2, handletextpad=0.4,
           columnspacing=1.6, borderaxespad=0.0)

# ---------------------------------------------------------------- checks: no two labels overlap, none leaves the page
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
clash = [(s, u) for (s, p), (u, q) in combinations(boxes, 2) if min(p.x1, q.x1) - max(p.x0, q.x0) > 1 and min(p.y1, q.y1) - max(p.y0, q.y0) > 1]
outside = [s for s, p in boxes if p.x0 < 0 or p.y0 < 0 or p.x1 > fig.bbox.x1 + 1 or p.y1 > fig.bbox.y1 + 1]
assert not clash and not outside, {"overlap": clash, "outside": outside}
for suffix in ("png", "pdf"):
    fig.savefig(HERE / f"mode_error_proposed.{suffix}", facecolor="white")
print(f"written; {len(boxes)} labels, no overlaps; size {W:.2f} x {H:.2f} in; {len(below)} medians below the reference change")
