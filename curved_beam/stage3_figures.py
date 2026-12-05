"""Stage 3 figure and table data for the curved-beam benchmark, read-only from the Stage 2 results.

Signed against absolute reach along the held-out trajectories: one point per case, method, quantity and mode,
    maximum over replicates and budgets. Points with absolute reach <= 1 and signed reach > 1 are the one-sided
    exceedances that absolute reach misses.
Outputs: results/stage3/curved_beam.pdf/.png and results/stage3/table.json.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import curved as C

HERE = Path(__file__).resolve().parent
S2 = HERE / "results" / "stage2"
OUT = HERE / "results" / "stage3"
OUT.mkdir(parents=True, exist_ok=True)
INK, GRID, MUTED = "#222222", "#d9d9d9", "#888888"
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # fixed order, as stageP_figure.py
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
CASES = ("C1", "C2", "C3", "C4", "C5")

# ----- reach points -----
points = {}
for f in sorted((S2 / "reduced").glob("*.json")):
    model, case = f.stem.split("__")
    method = model.split("_")[0]
    r = json.loads(f.read_text(encoding="utf-8"))
    for kind, label in (("displacement_coverage", "displacement"), ("velocity_coverage", "velocity")):
        for mode, cv in enumerate(r.get(kind, [])[:2]):  # S3 starts at zero: no training range to compare
            lo, hi = cv["training_interval"]
            a, b = cv["test_interval"]
            signed = max(b / hi if hi > 0 else np.inf, a / lo if lo < 0 else np.inf)
            key = (case, method, label, mode + 1)
            old = points.get(key, (0.0, 0.0))
            points[key] = (max(old[0], cv["absolute_reach"]), max(old[1], signed))

# ----- figure -----
fig, ax_b = plt.subplots(figsize=(4.2, 3.4), constrained_layout=True)

markers = {"M1": ("o", COLORS[0], "M1"), "M3": ("^", COLORS[1], "M3")}
for method, (marker, color, label) in markers.items():
    for kind, filled in (("displacement", True), ("velocity", False)):
        sel = [v for (c, m, k, _), v in points.items() if m == method and k == kind]
        if not sel:
            continue
        xs, ys = np.array(sel).T
        ax_b.scatter(xs, ys, s=22, marker=marker, facecolor=color if filled else "white", edgecolor=color,
                     lw=1.2, label=f"{label}, {kind}", zorder=3)
ax_b.axvline(1, color=INK, lw=0.8)
ax_b.axhline(1, color=INK, lw=0.8)
ax_b.plot([0.6, 1.35], [0.6, 1.35], color=MUTED, lw=0.8, ls=":")
ax_b.fill_between([0.6, 1.0], 1.0, 1.35, color=COLORS[3], alpha=0.12, lw=0)
ax_b.text(0.62, 1.015, "Missed by\nabsolute reach", va="bottom", fontsize=7, color=INK)
for (case, method, kind, mode), (a, s) in points.items():
    if a <= 1 < s:
        ax_b.annotate(f"{case}, {method}, S{mode}", (a, s), xytext=(-30, 10) if case == "C4" else (-40, 18), textcoords="offset points",
                      ha="right", fontsize=7, color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6})
ax_b.set_xlim(0.6, 1.35)
ax_b.set_ylim(0.6, 1.35)
ax_b.set_xlabel("Absolute reach")
ax_b.set_ylabel("Signed reach")
ax_b.grid(True, color=GRID, lw=0.5)
ax_b.legend(loc="lower right", fontsize=7, frameon=False)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"curved_beam.{ext}", dpi=300)

# ----- table data -----
results = json.loads((S2 / "results.json").read_text(encoding="utf-8"))
table = {}
for case in CASES:
    groups = results[case]["groups"]
    row = {"step_change_own_pct": results[case]["step_change"]["own_scale_pct"],
           "shares_first_last_10ms": results[case]["mean_linear_modal_shares_first_last_10ms"]}
    for method, names in (("M0", ["M0_none"]), ("M1", ["M1_small", "M1_large"]), ("M3", ["M3_small", "M3_large"])):
        medians = np.array([groups[n]["own_pct"]["median"] for n in names])
        row[method] = {"median_range_pct": [float(medians.min()), float(medians.max())],
                       "field_combined_axial_pct": [[groups[n]["median_field_pct"]["combined"],
                                                     groups[n]["median_field_pct"]["axial"]] for n in names]}
        reach = [v for (c, m, k, _), v in points.items() if c == case and m == method]
        if reach:
            row[method]["absolute_reach_max"], row[method]["signed_reach_max"] = map(float, np.max(reach, axis=0))
    table[case] = row
(OUT / "table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
for case, row in table.items():
    print(case, {m: (np.round(row[m]["median_range_pct"], 3).tolist(), round(row[m].get("absolute_reach_max", 0), 2),
                     round(row[m].get("signed_reach_max", 0), 2)) for m in ("M0", "M1", "M3")})
