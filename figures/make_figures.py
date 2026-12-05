"""Manuscript figures: study selection, evidence map and the numerical illustration (Section 4.6).

Usage: python -I make_figures.py
Reads extraction/Data extraction.xlsx and benchmarks/mixture-benchmark/results/stage2/correction/merged/results.json.
Study-selection counts are those reported in Sections 2.3-2.5 and 3.2; their arithmetic is asserted below.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300, "axes.linewidth": 0.6})


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name)


# ------------------------------------------------------------------ study selection
assert 28 + 194 + 69 + 733 == 1024 and 28 + 194 + 1 == 223 and 101 + 122 == 223 and 44 + 41 + 16 == 101
assert 1961 + 261 - 7 + 1 == 2216 and 7 + 684 + 112 + 1413 == 2216 and 7 + 684 - 1 - 1 == 689 and 239 + 450 == 689
assert 24 + 199 + 4 + 2 + 8 + 2 == 239 and 43 + 23 == 66


def flow():
    fig, ax = plt.subplots(figsize=(7.8, 7.4))
    ax.set_xlim(-0.5, 101)
    ax.set_ylim(0, 108)
    ax.axis("off")

    def box(x, y, w, h, text, fill="white", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=0.8, edgecolor=MUTED, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.9, linespacing=1.35, fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=0.8, shrinkA=0, shrinkB=0))

    ax.text(24.5, 106, "Original search (Scopus)", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(75, 106, "Supplementary searches", ha="center", fontsize=8.5, fontweight="bold")
    # side boxes sit between the stage they follow and the next one
    for x, items in ((0.5, [
        (93, 10, "Three queries: 1,090 entries,\n1,034 unique identifiers\n1,024 records after merging entries"),
        (74, 8, "1,024 titles and abstracts\nscreened"),
        (55, 8, "223 full texts sought\n(Include, Unsure and one\nadded by name)"),
        (36, 8, "101 full texts assessed"),
        (15, 9, "44 records included\n43 studies\n105 validation cases")]),
            (51, [
        (93, 10, "Citation tracing: 1,961 new records\nNTRS queries: 261 records\n7 in both; 1 pilot study added"),
        (74, 8, "2,216 titles and abstracts\nscreened"),
        (55, 8, "689 reports sought\n(after removing 1 second listing\nand 1 retracted record)"),
        (36, 8, "239 copies assessed"),
        (15, 9, "24 records included\n23 studies\n51 validation cases")])):
        for k, (y, h, text) in enumerate(items):
            box(x, y, 31, h, text, fill="#eef5fd" if k == 4 else "white")
            if k:
                previous = items[k - 1]
                arrow(x + 15.5, previous[0], x + 15.5, y + h)
    original = [(68.5, 7.5, ["Not advanced: 802", "69 Separate", "733 Exclude"]), (49.5, 5, ["Not obtained: 122"]),
                (30, 6.5, ["Exclude: 41", "Separate: 16"])]
    supplementary = [(68.5, 7.5, ["Not advanced: 1,525", "112 Separate", "1,413 Exclude"]), (49.5, 5, ["Not obtained: 450"]),
                     (30, 11.5, ["Exclude: 199", "Separate: 4", "Outside core: 2", "Unclear: 8", "Full text needed: 2"])]
    for x, stem, sides in ((32.4, 16, original), (82.4, 66.5, supplementary)):
        for middle, height, text in sides:
            box(x, middle - height / 2, 17.8, height, chr(10).join(text))
            arrow(stem, middle, x, middle)
    box(27, 1, 46, 7, "Synthesis: 66 studies, 156 validation cases", fill="#eef5fd", bold=True)
    arrow(16, 15, 40, 8)
    arrow(66.5, 15, 60, 8)
    save(fig, "study_selection.png")


# ------------------------------------------------------------------ evidence map
def evidence_map():
    wb = openpyxl.load_workbook(ROOT / "extraction" / "Data extraction.xlsx", data_only=True)
    ws = wb["Experiments"]
    head = [c.value for c in ws[1]]
    rows = [dict(zip(head, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
    targets = ["Restoring force", "Reduced dynamics", "Direct response", "Design-dependent operator"]
    held = ["New load history (static training)", "New load history (dynamic training)", "New load level", "New design parameter",
            "New initial condition", "New initial amplitude, same direction", "New modal mixture", "Forcing added to unforced model",
            "Unknown", "None (fitting data reconstructed)"]
    assert {r["Learned target"] for r in rows} <= set(targets) and {r["Held-out variable"] for r in rows} == set(held)
    cell = defaultdict(list)
    for r in rows:
        cell[(r["Held-out variable"], r["Learned target"])].append(r)
    count = np.array([[len(cell[(h, t)]) for t in targets] for h in held])
    assert count.sum() == 156
    error = lambda rs: sum(r["Trajectory error"] != "No counted numerical response error" for r in rs)
    assert error(rows) == 69
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    norm = matplotlib.colors.PowerNorm(0.5, vmin=1, vmax=count.max())
    for i, h in enumerate(held):
        for j, t in enumerate(targets):
            got = cell[(h, t)]
            colour = ramp(norm(len(got))) if got else "#f5f5f5"
            ax.add_patch(plt.Rectangle((j + 0.02, i + 0.03), 0.96, 0.94, facecolor=colour, edgecolor="none"))
            if got:
                light = norm(len(got)) < 0.55
                text = INK if light else "white"
                ax.text(j + 0.5, i + 0.36, f"{len(got)} ({len({r['No.'] for r in got})})", ha="center", va="center", fontsize=8.5,
                        fontweight="bold", color=text)
                ax.text(j + 0.5, i + 0.72, f"error in {error(got)}", ha="center", va="center", fontsize=6.8, color=text)
            else:
                ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", color=MUTED)
    ax.set_xlim(0, len(targets))
    ax.set_ylim(len(held), 0)
    ax.set_xticks(np.arange(len(targets)) + 0.5, ["Restoring\nforce", "Reduced\ndynamics", "Direct\nresponse", "Design-dependent\noperator"])
    ax.set_yticks(np.arange(len(held)) + 0.5, ["New load history (static training)", "New load history (dynamic training)", "New load level",
                                               "New design parameter", "New initial condition", "New initial amplitude, same direction",
                                               "New modal mixture", "Forcing added to unforced model", "Unknown",
                                               "None (fitting data reconstructed)"])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Learned quantity")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "evidence_map.png")


# ------------------------------------------------------------------ numerical illustration
STYLE = {"M0": ("#9c9c9c", "X"), "M1": ("#257de0", "o"), "M2": ("#f47230", "s"), "M3": ("#00b894", "^"), "M4": ("#191919", "D")}


def illustration():
    data = json.loads((ROOT / "benchmarks" / "mixture-benchmark" / "results" / "stage2" / "correction" / "merged" / "results.json")
                      .read_text(encoding="utf-8"))["cases"]
    modes = (1, 3, 5)
    t2 = data["T2"]["groups"]["M2_large"]
    own = [t2["measures"]["history"][i]["median"] for i in range(3)]
    energy = [t2["measures"]["common"][i]["median"] for i in range(3)]
    field = t2["field"]["field"]
    assert (round(own[2], 1), round(energy[2], 3), round(energy[1], 3), round(field, 3)) == (1.5, 0.014, 0.052, 0.032)
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    x = np.arange(3)
    ax.axhline(field, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(2.45, field * 0.9, f"combined field error {field:.3f}%", ha="right", va="top", fontsize=7.5)
    for values, label, marker, colour, shift in ((own, "Mode error (own peak)", "o", "#257de0", -0.09),
                                                 (energy, "Energy-scaled displacement error", "s", "#f47230", 0.09)):
        ax.plot(x + shift, values, marker=marker, linestyle="none", color=colour, markersize=7, label=label)
        for xi, v in zip(x + shift, values):
            ax.annotate(f"{v:.2g}", (xi, v), textcoords="offset points", xytext=(-8 if shift < 0 else 8, 0),
                        ha="right" if shift < 0 else "left", va="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(0.007, 4)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(x, [f"Mode {m}" for m in modes])
    ax.set_ylabel("Error, % (log scale)")
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    save(fig, "illustration_t2.png")

    cases = ["T1", "T2", "T3", "T4", "T5a", "T5b", "T6"]
    groups = [("M0", "M0_none"), ("M1", "M1_large"), ("M2", "M2_large"), ("M3", "M3_large"), ("M4", "M4_large")]
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.2), sharex=True, sharey=True)
    for i, (ax, mode) in enumerate(zip(axes, modes)):
        for k, (name, group) in enumerate(groups):
            colour, marker = STYLE[name]
            offset = (k - 2) * 0.13
            for c, case in enumerate(cases):
                value = data[case]["groups"][group]["measures"]["history"][i]["median"]
                if np.isfinite(value):
                    ax.plot(c + offset, value, marker=marker, color=colour, markersize=5, linestyle="none")
                else:
                    assert (name, case) == ("M3", "T6")
                    ax.annotate("M3 failed", (c + offset, 190), ha="center", va="center", fontsize=6.8, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 600)
        ax.set_title(f"Mode {mode}", fontsize=8.5, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        for c in range(1, len(cases)):
            ax.axvline(c - 0.5, color=GRID, linewidth=0.5)
    axes[1].set_ylabel("Mode error, % (log scale)")
    axes[-1].set_xticks(range(len(cases)), cases)
    axes[-1].set_xlim(-0.5, len(cases) - 0.5)
    handles = [Line2D([], [], color=STYLE[n][0], marker=STYLE[n][1], linestyle="none", markersize=5, label=n) for n, _ in groups]
    fig.legend(handles=handles, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.955))
    save(fig, "illustration_modes.png")


flow()
evidence_map()
illustration()
