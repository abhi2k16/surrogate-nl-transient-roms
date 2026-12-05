"""Figure: geometry, mesh, boundary conditions and retained modes of the benchmark beam (Section 6.1).

Run from benchmarks/mixture-benchmark:  python -I ../../reports/figures/make_geometry_figure.py
Read-only on the benchmark: it builds the 40-element reference model from common.py and renders it with PyVista.
The 3D solid is a visual extrusion of the 1D corotational beam mesh; thickness is exaggerated for visibility.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "benchmarks" / "mixture-benchmark"
sys.path.insert(0, str(BENCH))

import numpy as np
import pyvista as pv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common

OUT = HERE.parent / "latex" / "figures" / "beam_geometry.pdf"
TMP = HERE / "_geometry_tmp"
TMP.mkdir(exist_ok=True)

L, B, H = common.LENGTH * 1e3, common.WIDTH * 1e3, common.THICK * 1e3  # mm
T_SCALE = 6.0          # thickness exaggeration in the renderings
CLAMP = 12.0           # drawn clamp-block length, mm
SCALE = 0.25 * 228.6  # parallel-projection half-height, mm (fixed so all panels share one scale)
pv.global_theme.font.family = "arial"

model = common.Model()
n_el, n_node = model.n_elements, model.n_node
x = np.linspace(0.0, L, n_node)
assert n_el == 40 and n_node == 41


def beam_grid(w=None):
    """Structured hexahedral grid along the beam: one cell per finite element, w = transverse offset of each node (mm)."""
    w = np.zeros(n_node) if w is None else w
    h = H * T_SCALE
    ys = np.array([-B / 2, B / 2])
    zs = np.array([-h / 2, h / 2])
    X, Y, Z = np.meshgrid(x, ys, zs, indexing="ij")
    Z = Z + w[:, None, None]
    return pv.StructuredGrid(X, Y, Z)


def clamps(plotter, w_end=(0.0, 0.0)):
    for x0, sgn in ((0.0, -1), (L, 1)):
        blk = pv.Box(bounds=(x0 if sgn > 0 else x0 - CLAMP, x0 + CLAMP if sgn > 0 else x0,
                             -B / 2 - 3, B / 2 + 3, -H * T_SCALE / 2 - 4, H * T_SCALE / 2 + 4))
        plotter.add_mesh(blk, color="#8c8c8c", opacity=1.0, show_edges=False, smooth_shading=False)


def camera(p, zoom):
    p.enable_parallel_projection()
    p.camera_position = [(L / 2 + 0.25 * L, -L, 0.35 * L), (L / 2, 0, 0), (0, 0, 1)]
    p.camera.parallel_scale = SCALE / zoom  # same world scale in every panel


# (a) geometry and mesh -------------------------------------------------------
p = pv.Plotter(off_screen=True, window_size=(2400, 900))
p.set_background("white")
p.add_mesh(beam_grid(), color="#c9d3de", show_edges=True, edge_color="#26323f", line_width=1.2)
nodes = pv.PolyData(np.column_stack([x, np.full(n_node, -B / 2), np.full(n_node, H * T_SCALE / 2)]))
p.add_mesh(nodes, color="#1f4e79", point_size=4, render_points_as_spheres=True)
clamps(p)
camera(p, 1.0)
p.screenshot(TMP / "a.png", transparent_background=False)
p.close()

# (b) retained mode shapes -----------------------------------------------------
mode_png = []
for k, m in enumerate(common.MODES):
    shape = model.phi[:, k]
    assert shape.size == 3 * n_node  # nodal dofs (axial, transverse, rotation)
    w = shape[1::3]
    w = w / np.max(np.abs(w)) * (0.16 * L)  # display scaling only
    grid = beam_grid(w)
    # colour by normalised transverse displacement of the nearest node
    xi = np.clip(np.round(grid.points[:, 0] / (L / n_el)).astype(int), 0, n_el)
    grid["w"] = w[xi] / np.max(np.abs(w))
    p = pv.Plotter(off_screen=True, window_size=(2400, 900))
    p.set_background("white")
    p.add_mesh(beam_grid(), style="wireframe", color="#b0b0b0", line_width=0.8)
    p.add_mesh(grid, scalars="w", cmap="coolwarm", clim=(-1, 1), show_edges=True, edge_color="#26323f",
               line_width=0.8, show_scalar_bar=False)
    clamps(p)
    camera(p, 1.0)
    f = TMP / f"mode{m}.png"
    p.screenshot(f, transparent_background=False)
    p.close()
    mode_png.append((m, model.frequencies[m - 1], f))


imgs = [plt.imread(TMP / "a.png")] + [plt.imread(f) for _, _, f in mode_png]
mask = np.zeros(imgs[0].shape[:2], bool)
for im in imgs:
    mask |= (im[..., :3] < 0.98).any(axis=2)
r, c = np.where(mask)
r0, r1, c0, c1 = max(r.min() - 10, 0), r.max() + 10, max(c.min() - 10, 0), c.max() + 10  # one crop box for all panels

fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.6))
titles = ["(a) Geometry and 40-element mesh"] +          [f"({'bcd'[i]}) Mode {m}, {fhz:.1f} Hz" for i, (m, fhz, _) in enumerate(mode_png)]
for ax, im, tt in zip(axes.flat, imgs, titles):
    ax.imshow(im[r0:r1, c0:c1])
    ax.set_axis_off()
    ax.set_title(tt, fontsize=8.5, loc="left")
fig.subplots_adjust(wspace=0.04, hspace=0.12)
fig.savefig(OUT, bbox_inches="tight", dpi=300)
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=200)
print("wrote", OUT, [round(f, 1) for f in model.frequencies])
