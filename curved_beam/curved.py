"""Shared definitions for the curved-beam benchmark (reports/Structural ROM curved beam plan.md).

The structure is the flat beam of benchmarks/mixture-benchmark with a circular-arc rise h at midspan (upward, +y; the
centre of curvature lies below). Span, section, material, mesh density and clamps are unchanged. The corotational
element uses each segment's reference chord, so only this benchmark code differs from the flat beam's common.py:
node coordinates, the strain-energy routine (any segment length and angle), mode classification by symmetry, and
energy measured from the curved stress-free state.

Run from this folder as: PYTHONPATH=_boot python SCRIPT.py
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time
from pathlib import Path

import numpy as np

from fea_engine import elements as elmod
from fea_engine import geometry
from fea_engine import mesh as meshmod
from fea_engine.damping import RayleighDamping
from fea_engine.nonlinear_solver import solve_nonlinear_transient
from fea_engine.solver import FESystem

HERE = Path(__file__).resolve().parent
STAGEP = HERE / "results" / "stageP"

# Same beam as the flat benchmark (common.py there).
LENGTH, WIDTH, THICK = 0.2286, 0.0127, 0.000787
YOUNG, DENSITY = 204.8e9, 7870.0
AREA, INERTIA = WIDTH * THICK, WIDTH * THICK**3 / 12.0
MAT = (YOUNG, AREA, INERTIA)
BASE_ELEMENTS = 40
E0 = 0.530e-3  # flat-beam base level, J
ZETA = 0.005
OUTPUT_STEP = 1.0 / 64000.0
N_MODES = 12  # modes computed before classification


def arc_heights(x, rise):
    """Circular arc through (0, 0) and (LENGTH, 0) with height `rise` at midspan."""
    if rise == 0:
        return np.zeros_like(x)
    a = LENGTH / 2
    radius = (a**2 + rise**2) / (2 * rise)
    return np.sqrt(radius**2 - (x - a)**2) - (radius - rise)


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class Model:
    """Full finite element curved beam with mass-normalised linear modes classified by symmetry.

    rise_ratio is h/t. damping=(alpha, beta) for Rayleigh damping; None gives an undamped system.
    """

    def __init__(self, rise_ratio=0.0, n_elements=BASE_ELEMENTS, damping=None):
        flat = geometry.generate_mesh(dim=1, L=LENGTH, n=n_elements)
        nodes = np.array(flat.nodes, dtype=float)
        nodes[:, 1] = arc_heights(nodes[:, 0], rise_ratio * THICK)
        mesh = meshmod.Mesh(nodes, flat.elements, dim=2)
        n_node = len(nodes)
        system = FESystem(mesh, elmod.Beam2DCorotational())
        system.assemble_stiffness(MAT)
        system.assemble_mass(DENSITY * AREA)
        alpha, beta = damping if damping is not None else (0.0, 0.0)
        system.assemble_damping(RayleighDamping(alpha=alpha, beta=beta))
        system.fix_dofs([0, n_node - 1], [0, 1, 2])
        self.system, self.n_elements, self.n_node = system, n_elements, n_node
        self.rise_ratio, self.nodes = rise_ratio, nodes
        self.free = np.asarray(system.free_dofs)
        self.M = np.asarray(system.M)
        self.K = np.asarray(system.K)
        self.C = np.asarray(system.C)
        # Reference chords for the energy routine.
        d = np.diff(nodes, axis=0)
        self._dX, self._L0, self._phi0 = d, np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])

        frequencies, shapes = system.solve_modal(n_modes=N_MODES)
        shapes = np.asarray(shapes)[:, :N_MODES].copy()
        for k in range(N_MODES):
            shapes[:, k] /= np.sqrt(shapes[:, k] @ self.M @ shapes[:, k])
        self.mid, self.quarter = 3 * (n_elements // 2) + 1, 3 * (n_elements // 4) + 1
        v = shapes[1::3, :]  # transverse (y) displacement at every node
        symmetry = np.sum(v * v[::-1], axis=0) / np.sum(v * v, axis=0)  # +1 symmetric, -1 antisymmetric
        self.symmetric = symmetry > 0
        # Sign: positive (upward) midspan displacement for symmetric modes, positive left quarter span otherwise.
        for k in range(N_MODES):
            probe = self.mid if self.symmetric[k] else self.quarter
            shapes[:, k] *= np.sign(shapes[probe, k])
        self.symmetry_index = symmetry
        self.frequencies = np.asarray(frequencies[:N_MODES])
        self.shapes = shapes
        self.sym_index = [k for k in range(N_MODES) if self.symmetric[k]][:3]  # S1, S2, S3
        self.anti_index = [k for k in range(N_MODES) if not self.symmetric[k]]  # A1, A2, ...
        self.phi = shapes[:, self.sym_index]
        self.lam = (2 * np.pi * self.frequencies[self.sym_index])**2

    # ----- energy and forces -----
    def strain_energy(self, u):
        """Elastic energy of the corotational elements for any reference chord; u is one state or a stack."""
        u = np.atleast_2d(u)
        nodal = u.reshape(len(u), -1, 3)
        delta = np.diff(nodal[..., :2], axis=1)
        dx = self._dX[None] + delta
        length = np.hypot(dx[..., 0], dx[..., 1])
        extension = length - self._L0
        beta = wrap(np.arctan2(dx[..., 1], dx[..., 0]) - self._phi0)
        left = wrap(nodal[:, :-1, 2] - beta)
        right = wrap(nodal[:, 1:, 2] - beta)
        energy = (0.5 * YOUNG * AREA / self._L0 * extension**2
                  + 2 * YOUNG * INERTIA / self._L0 * (left**2 + left * right + right**2)).sum(axis=1)
        return energy

    def internal_force(self, u):
        return np.asarray(self.system.assemble_internal_force(u, MAT))

    def tangent(self, u):
        return np.asarray(self.system.assemble_tangent_stiffness(u, MAT))

    def lowest_eigen(self, u):
        """Lowest eigenvalue and eigenvector (free DOFs) of the tangent stiffness."""
        kt = self.tangent(u)[np.ix_(self.free, self.free)]
        w, z = np.linalg.eigh(0.5 * (kt + kt.T))
        return w[0], z[:, 0]

    def is_symmetric_field(self, z_free):
        z = np.zeros(self.system.n_dof)
        z[self.free] = z_free
        v = z[1::3]
        return float(np.sum(v * v[::-1]) / max(np.sum(v * v), 1e-300))

    # ----- condensed static states -----
    def condensed(self, q, phi=None, u_guess=None, steps=8, max_iter=60):
        """Static state with prescribed modal coordinates q of the basis phi: F_int(u) = M phi g, phi' M u = q.

        All other deformation relaxes (implicit condensation). Returns u and the modal load g, or raises.
        The force residual is measured against the size of the element forces that cancel at the nodes,
        |K0| |u| + |M phi| |g|; relative to the net force it has a round-off floor near 1e-6 (Stage P step 1).
        """
        tol_force, tol_q = 1e-9, 1e-9
        abs_k = np.abs(self.K[np.ix_(self.free, self.free)])
        phi = self.phi if phi is None else phi
        free = self.free
        load = (self.M @ phi)[free]
        n, m = len(free), phi.shape[1]
        q = np.asarray(q, float)
        g = np.zeros(m)
        if u_guess is None:
            fractions = [s / steps for s in range(1, steps + 1)]
            u = phi @ (q * fractions[0])
        else:
            fractions = [1.0]
            u = u_guess.copy()
        for frac in fractions:
            target = q * frac
            for iteration in range(max_iter):
                internal = self.internal_force(u)[free]
                r1 = internal - load @ g
                r2 = load.T @ u[free] - target
                scale_f = max(np.linalg.norm(abs_k @ np.abs(u[free]) + np.abs(load) @ np.abs(g)), 1e-30)
                e1 = np.linalg.norm(r1) / scale_f
                e2 = np.linalg.norm(r2) / max(np.linalg.norm(target), 1e-30)
                if e1 < tol_force and e2 < tol_q:
                    break
                jac = np.zeros((n + m, n + m))
                jac[:n, :n] = self.tangent(u)[np.ix_(free, free)]
                jac[:n, n:] = -load
                jac[n:, :n] = load.T
                row = 1.0 / np.maximum(np.abs(jac).max(axis=1), 1e-300)
                delta = np.linalg.solve(jac * row[:, None], -np.r_[r1, r2] * row)
                u[free] += delta[:n]
                g = g + delta[n:]
            else:
                raise RuntimeError(f"condensed state did not converge (residuals {e1:.1e}, {e2:.1e}) at fraction {frac}")
        return u, g

    def static_load(self, load_free, steps=10, max_iter=40, tol=1e-9):
        """Load-controlled static solution F_int(u) = load (free DOFs), in equal load steps from zero.

        Residual measured against |K0||u| + |load|, as in `condensed`. Returns the full displacement vector or raises.
        """
        free = self.free
        abs_k = np.abs(self.K[np.ix_(free, free)])
        u = np.zeros(self.system.n_dof)
        for step in range(1, steps + 1):
            target = load_free * step / steps
            for _ in range(max_iter):
                r = self.internal_force(u)[free] - target
                scale = max(np.linalg.norm(abs_k @ np.abs(u[free]) + np.abs(target)), 1e-30)
                if np.linalg.norm(r) / scale < tol:
                    break
                u[free] -= np.linalg.solve(self.tangent(u)[np.ix_(free, free)], r)
            else:
                raise RuntimeError(f"static solution did not converge at load step {step}")
        return u

    def start_state(self, shares, signs, level, steps=6, max_iter=60):
        """Static equilibrium under modal loads M phi f with the requested linear modal energy shares and strain
        energy `level` (from the stress-free curved shape). Same equations and tolerances as the flat benchmark's
        common.Model.start_state:  F_int(u) = M phi f,  phi' M u = k d,  U(u) = level,  d_i = sign_i sqrt(share_i/lambda_i).
        """
        shares, signs = np.asarray(shares, float), np.asarray(signs, float)
        assert abs(shares.sum() - 1) < 1e-12
        d = signs * np.sqrt(shares / self.lam)
        free = self.free
        force_tol = 1e-6 * max(1.0, (self.n_elements / BASE_ELEMENTS)**3)
        load = (self.M @ self.phi)[free]
        n, m = len(free), len(self.lam)
        energy = level / steps
        k = np.sqrt(2 * energy)
        u = self.phi @ (k * d)
        f = self.lam * k * d
        history = []
        for step in range(1, steps + 1):
            energy = level * step / steps
            if step > 1:
                factor = np.sqrt(step / (step - 1))
                u, f, k = u * factor, f * factor, k * factor
            for iteration in range(max_iter):
                internal = self.internal_force(u)[free]
                r1 = internal - load @ f
                r2 = load.T @ u[free] - k * d
                r3 = self.strain_energy(u)[0] - energy
                e1 = np.linalg.norm(r1) / max(np.linalg.norm(load @ f), 1e-30)
                e2 = np.linalg.norm(r2) / np.linalg.norm(k * d)
                e3 = abs(r3) / energy
                if e1 < force_tol and e2 < 1e-9 and e3 < 1e-9:
                    break
                jac = np.zeros((n + m + 1, n + m + 1))
                jac[:n, :n] = self.tangent(u)[np.ix_(free, free)]
                jac[:n, n:n + m] = -load
                jac[n:n + m, :n] = load.T
                jac[n:n + m, -1] = -d
                jac[-1, :n] = internal
                scale = 1.0 / np.maximum(np.abs(jac).max(axis=1), 1e-300)
                delta = np.linalg.solve(jac * scale[:, None], -np.r_[r1, r2, r3] * scale)
                u[free] += delta[:n]
                f = f + delta[n:n + m]
                k = k + delta[-1]
            else:
                raise RuntimeError(f"start state did not converge at step {step}: residuals {e1:.1e} {e2:.1e} {e3:.1e}")
            history.append(iteration)
        q = self.phi.T @ (self.M @ u)
        got = self.lam * q**2 / np.sum(self.lam * q**2)
        return {"u": u, "q": q, "f": f, "energy": float(self.strain_energy(u)[0]), "shares": got,
                "signs": np.sign(q) * (shares > 0), "force_residual": float(e1), "iterations": history}

    # ----- time integration -----
    def release(self, u0, v0, duration, dt, tol=1e-5):
        class NoLoad:
            def force_at(self, t, n_dof, npn):
                return np.zeros(n_dof)

        start = time.perf_counter()
        t, u = solve_nonlinear_transient(self.system, MAT, NoLoad(), duration, dt, beta=0.25, gamma=0.5,
                                         u0=u0, v0=v0, tol=tol, max_iter=40)
        seconds = time.perf_counter() - start
        v = np.empty_like(u)
        v[0] = v0
        rate = 2.0 * np.diff(u, axis=0) / dt
        for n in range(len(rate)):  # average-acceleration Newmark relation, as in the flat benchmark
            v[n + 1] = rate[n] - v[n]
        return t, u, v, seconds


def rayleigh_for(model):
    """Rayleigh coefficients giving ZETA at S1 and S2 of the given (base-mesh) model."""
    w1, w2 = 2 * np.pi * model.frequencies[model.sym_index[:2]]
    return 2 * ZETA * w1 * w2 / (w1 + w2), 2 * ZETA / (w1 + w2)


# ---------------- Stage 0 onwards (plan: "Stage P outcome and Stage 0 definitions") ----------------
STAGE0 = HERE / "results" / "stage0"
RISE = 4.0  # h/t chosen in Stage P
E_C = 0.0013195962413306392  # J, 0.3 x downward barrier at h/t = 4 (results/stageP/sweep.json)
WINDOW = 0.08
TRAIN_WINDOW = 0.4


def case(role, shares, signs, level=1.0):
    return {"role": role, "shares": shares, "signs": signs, "level": level}


# Shares and signs for S1, S2, S3.
CASES = {
    "A": case("training", (0.90, 0.10, 0.0), (1, 1, 1)),
    "B": case("training", (0.50, 0.50, 0.0), (1, 1, 1)),
    "Ap": case("training, large budget", (0.90, 0.10, 0.0), (1, 1, 1), 0.75),
    "Bp": case("training, large budget", (0.50, 0.50, 0.0), (1, 1, 1), 0.75),
    "V": case("setting selection", (0.80, 0.20, 0.0), (1, 1, 1)),
    "C1": case("held out", (0.70, 0.30, 0.0), (1, 1, 1)),
    "C2": case("held out", (0.70, 0.30, 0.0), (1, -1, 1)),
    "C3": case("held out", (0.70, 0.30, 0.0), (-1, 1, 1)),
    "C4": case("held out", (0.70, 0.30, 0.0), (-1, -1, 1)),
    "C5": case("held out", (0.70, 0.30, 0.0), (1, 1, 1), 1.5),
    # Development only (G6): never used for fitting or setting selection.
    "Dpp": case("development G6", (0.60, 0.40, 0.0), (1, 1, 1), 1.5),
    "Dpm": case("development G6", (0.60, 0.40, 0.0), (1, -1, 1), 1.5),
    "Dmp": case("development G6", (0.60, 0.40, 0.0), (-1, 1, 1), 1.5),
    "Dmm": case("development G6", (0.60, 0.40, 0.0), (-1, -1, 1), 1.5),
}
CONVERGENCE_CASES = ("A", "B", "Ap", "Bp", "V")
DEVELOPMENT_CASES = ("Dpp", "Dpm", "Dmp", "Dmm")
_DAMPING = None


def damping():
    """Rayleigh coefficients from S1 and S2 of the 40-element model at RISE, fixed for every mesh."""
    global _DAMPING
    if _DAMPING is None:
        _DAMPING = rayleigh_for(Model(RISE))
    return _DAMPING


def benchmark_model(n_elements=BASE_ELEMENTS, damped=True):
    return Model(RISE, n_elements, damping=damping() if damped else None)


def case_state(model, name):
    c = CASES[name]
    state = model.start_state(c["shares"], c["signs"], c["level"] * E_C)
    state["v"] = np.zeros(model.system.n_dof)
    return state


def mode_change(coarse, fine):
    rms = np.sqrt(np.mean((coarse - fine)**2, axis=0))
    return 100 * rms / np.max(np.abs(fine), axis=0)


def common_scale_change(coarse, fine, lam, level=E_C):
    rms = np.sqrt(np.mean((coarse - fine)**2, axis=0))
    return 100 * np.sqrt(lam) * rms / np.sqrt(2 * level)
