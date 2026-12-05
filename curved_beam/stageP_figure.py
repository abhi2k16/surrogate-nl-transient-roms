"""Stage P sweep figure: frequencies, barrier energy and even-force fraction against h/t (results/stageP/sweep.json)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "results" / "stageP" / "sweep.json").read_text(encoding="utf-8"))
rises = np.array(d["rises_h_over_t"], float)
rows = [d["per_rise"][str(r)] for r in d["rises_h_over_t"]]
chosen = d["chosen_h_over_t"]
INK, GRID = "#222222", "#d9d9d9"
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # fixed order

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), constrained_layout=True)

# (a) frequencies of the first six modes, symmetric filled, antisymmetric open
ax = axes[0]
freqs = np.array([r["frequencies_hz_first6"] for r in rows])
syms = np.array([[s == "S" for s in r["symmetry_first6"]] for r in rows])
ax.scatter(np.repeat(rises, 6)[syms.ravel()], freqs.ravel()[syms.ravel()], s=12, color=COLORS[0], label="Symmetric", zorder=3)
ax.scatter(np.repeat(rises, 6)[~syms.ravel()], freqs.ravel()[~syms.ravel()], s=12, facecolor="white",
           edgecolor=COLORS[1], lw=1, label="Antisymmetric", zorder=3)
ax.set_xlabel("Rise $h/t$")
ax.set_ylabel("Linear frequency (Hz)")
ax.set_title("(a) First six modes", loc="left", fontsize=8)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

# (b) barrier energy (downward limit point) and test level
ax = axes[1]
bar = np.array([r["barrier_down"]["energy"] if r["barrier_down"]["critical"] else np.nan for r in rows]) * 1e3
level = np.array([r["test_level_J"] for r in rows]) * 1e3
ax.plot(rises, bar, color=COLORS[0], lw=2, marker="o", ms=4, label="Downward barrier")
ax.plot(rises, level, color=COLORS[2], lw=2, marker="s", ms=4, label="Test level $E_c$")
ax.set_yscale("log")
ax.set_xlabel("Rise $h/t$")
ax.set_ylabel("Strain energy (mJ)")
ax.set_title("(b) Barrier and test level", loc="left", fontsize=8)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

# (c) even-force fraction at E_c
ax = axes[2]
for c, key in zip(COLORS, ("S1", "S2", "A", "B")):
    vals = np.array([r["even_force"][key]["fraction"] for r in rows], float)
    ax.plot(rises, vals, color=c, lw=2, marker="o", ms=4, label={"A": "Mixture A", "B": "Mixture B"}.get(key, key))
ax.axhline(0.2, color=INK, lw=0.8, ls="--")
ax.text(8.0, 0.2, "0.2 rule", ha="right", va="bottom", fontsize=7, color=INK)
ax.set_xlabel("Rise $h/t$")
ax.set_ylabel("Even / odd part")
ax.set_title("(c) Even-force fraction at $E_c$", loc="left", fontsize=8)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

for ax in axes:
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if chosen is not None:
        ax.axvline(chosen, color="#888888", lw=4, alpha=0.25, zorder=0)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "results" / "stageP" / f"sweep_figure.{ext}", dpi=200)
print("written")
