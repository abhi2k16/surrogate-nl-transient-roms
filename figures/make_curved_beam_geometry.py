"""Render the curved-beam geometry and retained modes in the flat-beam style.

Run from the project root with the curved benchmark's _boot on PYTHONPATH.
The solid-looking cells are display extrusions of the line elements.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

REPORTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORTS.parent / "benchmarks" / "curved-beam-benchmark"))

import curved
from fea_engine.mesh import MultiBlockMesh
from fea_engine.visualization.pyvista_plot import to_pyvista


def main():
    model = curved.Model(curved.RISE)
    mesh = model.system.mesh
    grid = to_pyvista(MultiBlockMesh(mesh.nodes, {"line2": mesh.elements}, dim=2))
    cells = grid.cells.reshape(-1, 3)
    assert (grid.n_points, grid.n_cells) == (41, 40)
    assert np.all(cells[:, 0] == 2)
    x, y = (1000 * grid.points[:, :2]).T
    assert np.array_equal(cells[:, 1:], np.column_stack([np.arange(40), np.arange(1, 41)]))
    length, width, thickness = 1000 * np.array([curved.LENGTH, curved.WIDTH, curved.THICK])
    centreline = 4 * y
    display_thickness = 6 * thickness
    clamp_length = 12
    symmetric_modes = list(model.sym_index[:3])

    def extrusion(z, normalized=None):
        X, Y, Z = np.meshgrid(x, [-width / 2, width / 2],
                              [-display_thickness / 2, display_thickness / 2], indexing="ij")
        display_grid = pv.StructuredGrid(X, Y, Z + z[:, None, None])
        if normalized is not None:
            display_grid["transverse"] = np.broadcast_to(normalized[:, None, None], X.shape).ravel(order="F")
        return display_grid

    def render(normalized=None):
        plotter = pv.Plotter(off_screen=True, window_size=(2400, 900))
        try:
            plotter.set_background("white")
            if normalized is None:
                plotter.add_mesh(extrusion(centreline), color="#c9d3de", show_edges=True,
                                 edge_color="#26323f", line_width=1.2)
                points = np.column_stack([x, np.full(len(x), -width / 2), centreline + display_thickness / 2])
                plotter.add_mesh(pv.PolyData(points), color="#1f4e79", point_size=4,
                                 render_points_as_spheres=True)
            else:
                plotter.add_mesh(extrusion(centreline), style="wireframe", color="#b0b0b0", opacity=0.45)
                plotter.add_mesh(extrusion(centreline + 0.16 * length * normalized, normalized),
                                 scalars="transverse", cmap="coolwarm", clim=(-1, 1),
                                 show_edges=True, edge_color="#26323f", line_width=0.8,
                                 show_scalar_bar=False)
            for left, right in ((-clamp_length, 0), (length, length + clamp_length)):
                clamp = pv.Box(bounds=(left, right, -width / 2 - 3, width / 2 + 3,
                                       -display_thickness / 2 - 4, display_thickness / 2 + 4))
                plotter.add_mesh(clamp, color="#8c8c8c", smooth_shading=False)
            plotter.enable_parallel_projection()
            plotter.camera_position = [(0.75 * length, -length, 0.35 * length),
                                       (length / 2, 0, 0), (0, 0, 1)]
            plotter.camera.parallel_scale = 0.25 * length
            return plotter.screenshot(return_img=True)
        finally:
            plotter.close()

    images = [render()]
    titles = ["(a) Geometry and 40-element mesh"]
    for n, mode in enumerate(symmetric_modes, start=1):
        displacement = model.shapes[1::3, mode].copy()
        displacement[[0, -1]] = 0.0
        displacement /= np.max(np.abs(displacement))
        images.append(render(displacement))
        titles.append(f"({'abcd'[n]}) S{n} (mode {mode + 1}), {model.frequencies[mode]:.1f} Hz")

    mask = np.logical_or.reduce([np.any(image[:, :, :3] < 250, axis=2) for image in images])
    rows, cols = np.where(mask)
    crop = np.s_[max(0, rows.min() - 10):rows.max() + 11, max(0, cols.min() - 10):cols.max() + 11]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.6))
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image[crop])
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.5, loc="left")
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    target = REPORTS / "latex" / "figures" / "curved_beam_geometry.pdf"
    fig.savefig(target, bbox_inches="tight", dpi=300)
    fig.savefig(target.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Wrote", target, titles)


if __name__ == "__main__":
    main()
