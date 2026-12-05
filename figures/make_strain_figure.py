"""Surface strain of case T2 from the full model and the frozen M2 (large budget) fits (post-test; read-only on results/).

Usage: python -I make_strain_figure.py   (writes reports/latex/figures/t2_strain.pdf and prints the numbers quoted in the manuscript)

Strain of the corotational beam elements: membrane strain = extension / element length, and bending surface strain = (h/2) times the curvature at the
element midpoint, curvature = (right - left) / element length from the end rotations relative to the chord (the same quantities as the element strain
energy in common.Model.strain_energy). Top-surface strain = membrane + bending. Two locations were fixed before the comparison: the element next to the
clamp (element 1) and midspan (the mean of elements 20 and 21).
"""
import numpy

_blas = numpy.eye(200)
_blas @ _blas

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "mixture-benchmark"
sys.path.insert(0, str(BENCH))
import common as C  # noqa: E402
import rom  # noqa: E402
import stage2  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "latex" / "figures"
LE = C.LENGTH / C.BASE_ELEMENTS
HALF = C.THICK / 2


def surface_strain(u_full):
    """Top-surface strain of every element (rows: time samples)."""
    nodal = np.atleast_2d(u_full).reshape(len(np.atleast_2d(u_full)), -1, 3)
    delta = np.diff(nodal, axis=1)
    dx, dy = LE + delta[..., 0], delta[..., 1]
    membrane = (np.hypot(dx, dy) - LE) / LE
    rotation = np.arctan2(dy, dx)
    left, right = nodal[:, :-1, 2] - rotation, nodal[:, 1:, 2] - rotation
    return membrane + HALF * (right - left) / LE


def sites(strain):
    return {"clamped end (element 1)": strain[:, 0], "midspan (elements 20 and 21)": 0.5 * (strain[:, 19] + strain[:, 20])}


full = rom.Full()
start = np.load(C.STAGE0 / "start_states.npz")
ref = np.load(stage2.reference_path("T2", "fine", False))
u_ref = ref["u"]
lam = ref["lam"][stage2.MODE_COLUMNS]
t = np.arange(len(u_ref)) * stage2.FIELD_EVERY * stage2.DT * 1e3
reference = sites(surface_strain(u_ref))

# sanity checks of the strain routine: a rigid rotation gives no strain, and a uniform stretch gives its own strain
nn = C.BASE_ELEMENTS + 1
x = np.arange(nn) * LE
theta = 0.3
rigid = np.zeros((1, nn, 3))
rigid[0, :, 0] = x * (np.cos(theta) - 1)
rigid[0, :, 1] = x * np.sin(theta)
rigid[0, :, 2] = theta
assert np.abs(surface_strain(rigid.reshape(1, -1))).max() < 1e-12
stretch = np.zeros((1, nn, 3))
stretch[0, :, 0] = 1e-3 * x
assert np.allclose(surface_strain(stretch.reshape(1, -1)), 1e-3)

results = {}
runs = {}
for name in ["M0_none_0"] + [f"M2_large_{i}" for i in range(1, 6)]:
    model = rom.load_model(stage2.FROZEN / f"{name}.npz")
    q0, v0 = model.initial(full, start["u_40_T2"][full.free], start["v_40_T2"][full.free])
    run = model.simulate(q0, v0, lam)
    assert run["status"] == "ok", (name, run["status"])
    field = model.field(run["q"][::stage2.FIELD_EVERY], run["v"][::stage2.FIELD_EVERY])
    u = np.zeros((len(field), full.model.system.n_dof))
    u[:, full.free] = field
    runs[name] = sites(surface_strain(u))
    for site, ref_strain in reference.items():
        scale = np.abs(ref_strain).max()
        rms = 100 * np.sqrt(np.mean((runs[name][site] - ref_strain) ** 2)) / scale
        peak = 100 * (np.abs(runs[name][site]).max() - scale) / scale
        results[(name, site)] = (rms, peak)

print("reference peak surface strain (microstrain):", {k: round(1e6 * np.abs(v).max(), 1) for k, v in reference.items()})
for site in reference:
    for group, label in (("M2_large_", "M2 large budget"), ("M0_none_", "M0 linear")):
        rows = [v for (n, s_), v in results.items() if s_ == site and n.startswith(group)]
        rms = np.array([r[0] for r in rows])
        peak = np.array([r[1] for r in rows])
        print(f"{site:32s} {label:16s} RMS error % of peak: median {np.median(rms):.3f} range {rms.min():.3f}-{rms.max():.3f} | peak error %: median {np.median(peak):+.3f} range {peak.min():+.3f} to {peak.max():+.3f}")

fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
for col, site in enumerate(reference):
    top, bottom = axes[0, col], axes[1, col]
    scale = 1e6
    top.plot(t, scale * reference[site], color="black", lw=1.4, label="Full FE model")
    top.plot(t, scale * runs["M2_large_1"][site], color="#c0392b", lw=1.0, ls="--", label="M2, large budget (fit 1)")
    top.plot(t, scale * runs["M0_none_0"][site], color="#7f8c8d", lw=0.9, ls=":", label="M0, linear modes")
    top.set_title(site, fontsize=10)
    for name in (f"M2_large_{i}" for i in range(1, 6)):
        bottom.plot(t, scale * (runs[name][site] - reference[site]), color="#c0392b", lw=0.7, alpha=0.9 if name.endswith("_1") else 0.45)
    bottom.axhline(0, color="black", lw=0.5)
    bottom.set_xlabel("time (ms)")
    if col == 0:
        top.set_ylabel("strain (microstrain)")
        bottom.set_ylabel("M2 minus FE (microstrain)")
axes[0, 0].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "t2_strain.pdf")
print("written")
