"""Figure 5: case T2, large-budget M2 fit. Usage: python -I make_t2_figure.py

(a) Reference modal coordinates of modes 1, 3 and 5, each divided by its own peak, with the peak given as a share of the
    mode-1 peak. Mode 5 starts at zero and is excited only through coupling.
(b) Median over five replicates of the error in each mode relative to its own peak and on the common energy scale, and
    the combined displacement-field error. Bars give the replicate range where it is wider than the symbol.

Reads benchmarks/mixture-benchmark/results/stage2/correction/merged/results.json and results/stage2/reference/T2_fine.npz.
Writes illustration_t2.pdf and .png beside this script. Fails if the data disagree with the manuscript text.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STAGE2 = ROOT / "benchmarks" / "mixture-benchmark" / "results" / "stage2"
INK, SECOND, GRID = "#191919", "#52514e", "#dddcd6"
M2 = "#f47230"                                     # M2 color and marker of Figure 7
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                     "savefig.dpi": 300, "axes.linewidth": 0.6, "axes.edgecolor": SECOND, "xtick.color": INK, "ytick.color": INK})

MODES = (1, 3, 5)
case = json.loads((STAGE2 / "correction" / "merged" / "results.json").read_text(encoding="utf-8"))["cases"]["T2"]
group = case["groups"]["M2_large"]
own = group["measures"]["history"]
energy = group["measures"]["common"]
field = group["field"]["field"]
ref = np.load(STAGE2 / "reference" / "T2_fine.npz")
t_ms, q = ref["t"] * 1e3, ref["q"][:, [m - 1 for m in MODES]]
peak = np.abs(q).max(axis=0)

# ---------------------------------------------------------------- checks against the manuscript text
assert group["replicates"] == 5 and not group["failures"]
assert (round(own[2]["median"], 1), round(energy[2]["median"], 3), round(energy[1]["median"], 3), round(field, 3)) == (1.5, 0.014, 0.052, 0.032)
assert round(100 * peak[2] / peak[0], 2) == 0.14 and abs(q[0, 2]) < 1e-12 * peak[0]
assert np.allclose(peak, np.array(case["reference_peak_q"])[[0, 1, 2]])

# ---------------------------------------------------------------- drawing
fig = plt.figure(figsize=(6.7, 2.9))
gs = GridSpec(3, 2, figure=fig, width_ratios=(1.15, 1.0), wspace=0.26, hspace=0.42, left=0.075, right=0.99, top=0.90, bottom=0.15)

# (a) reference modal histories, each on its own scale
for row, mode in enumerate(MODES):
    ax = fig.add_subplot(gs[row, 0])
    ax.plot(t_ms, q[:, row] / peak[row], color=INK, linewidth=0.45)
    ax.axhline(0, color=GRID, linewidth=0.5, zorder=0)
    ax.set_xlim(0, t_ms[-1])
    ax.set_ylim(-1.25, 1.25)
    ax.set_yticks([-1, 0, 1])
    ax.spines[["top", "right"]].set_visible(False)
    share = 100 * peak[row] / peak[0]
    ax.text(0.0, 1.04, f"Mode {mode}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.2, fontweight="bold")
    ax.text(1.0, 1.04, "peak amplitude (reference for the others)" if row == 0 else f"peak = {share:.2g}% of the mode-1 peak",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=SECOND)
    if row < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time (ms)")
    if row == 1:
        ax.set_ylabel("Reference modal coordinate / own peak")
    if row == 0:
        ax.set_title("(a) Full-model reference", loc="left", fontsize=8, fontweight="bold", pad=13)

# (b) errors of the M2 fit
ax = fig.add_subplot(gs[:, 1])
x = np.array([0, 1, 2])
xf = 3.3                                            # combined field error set apart from the per-mode measures
for xi, a, b in zip(x, own, energy):
    ax.plot([xi - 0.13, xi + 0.13], [a["median"], b["median"]], color=GRID, linewidth=1.6, zorder=1)
for values, fill, label, dx in ((own, M2, "Mode error, own peak", -1), (energy, "white", "Mode error, common energy scale", 1)):
    med = np.array([v["median"] for v in values])
    lo, hi = med - [v["min"] for v in values], [v["max"] for v in values] - med
    ax.errorbar(x + 0.13 * dx, med, yerr=[lo, hi], fmt="s", markersize=6.2, markerfacecolor=fill, markeredgecolor=M2,
                markeredgewidth=1.3, ecolor=M2, elinewidth=0.9, capsize=0, zorder=3, label=label)
    for xi, v in zip(x + 0.13 * dx, med):
        ax.annotate(f"{v:.2g}%", (xi, v), textcoords="offset points", xytext=(8 * dx, 0), ha="left" if dx > 0 else "right",
                    va="center", fontsize=6.8, color=INK)
ax.plot(xf, field, marker="D", markersize=6, color=INK, linestyle="none", zorder=3)
ax.annotate(f"{field:.3f}%", (xf, field), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=6.8)
ax.axvline(2.65, color=GRID, linewidth=0.6)
ax.set_yscale("log")
ax.set_ylim(5e-3, 20)
ax.set_xlim(-1.05, 3.85)
ax.set_xticks(list(x) + [xf], ["Mode 1", "Mode 3", "Mode 5", "Combined\nfield"])
ax.set_ylabel("Error (%)")
ax.grid(axis="y", which="major", color=GRID, linewidth=0.5)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("(b) Large-budget M2 error", loc="left", fontsize=8, fontweight="bold", pad=13)
handles = [Line2D([], [], marker="s", color=M2, markerfacecolor=M2, linestyle="none", markersize=5.5, label="Mode, own peak"),
           Line2D([], [], marker="s", color=M2, markerfacecolor="white", markeredgewidth=1.3, linestyle="none", markersize=5.5,
                  label="Mode, common energy scale"),
           Line2D([], [], marker="D", color=INK, linestyle="none", markersize=5, label="Combined field, peak nodal norm")]
ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6.8, handletextpad=0.4, borderaxespad=0.2)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"illustration_t2.{ext}", facecolor="white")
plt.close(fig)
print("illustration_t2.pdf/.png")
