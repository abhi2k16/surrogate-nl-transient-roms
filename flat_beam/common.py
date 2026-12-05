"""Shared definitions for the mixture benchmark (reports/Structural ROM benchmark plan.md).

Reference model, case definitions, start states, time integration and measures. Values fixed here follow the
approved plan of 29 November 2026.
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time
from pathlib import Path

import numpy as np

from fea_engine import elements as elmod
from fea_engine import geometry
from fea_engine.damping import RayleighDamping
from fea_engine.nonlinear_solver import solve_nonlinear_transient
from fea_engine.solver import FESystem

HERE = Path(__file__).resolve().parent
STAGE0 = HERE / "results" / "stage0"

# Beam of He et al. (2023) as used in benchmarks/flat-beam.
LENGTH, WIDTH, THICK = 0.2286, 0.0127, 0.000787
YOUNG, DENSITY = 204.8e9, 7870.0
AREA, INERTIA = WIDTH * THICK, WIDTH * THICK**3 / 12.0
MAT = (YOUNG, AREA, INERTIA)
BASE_ELEMENTS = 40

# Clamped-clamped bending frequencies from Euler-Bernoulli theory (Hz), modes 1-5.
_BETA_L = np.array([4.730040744862704, 7.853204624095838, 10.995607838001671, 14.137165491257464, 17.278759657399480])
THEORY_HZ = _BETA_L**2 * np.sqrt(YOUNG * INERTIA / (DENSITY * AREA * LENGTH**4)) / (2 * np.pi)

# Rayleigh damping: ratio ZETA at modes 1 and 3, fixed from theory so that it is the same on every mesh.
ZETA = 0.005
_W1, _W3 = 2 * np.pi * THEORY_HZ[[0, 2]]
ALPHA = 2 * ZETA * _W1 * _W3 / (_W1 + _W3)
BETA = 2 * ZETA / (_W1 + _W3)

E0 = 0.530e-3  # base level, J
MODES = (1, 3, 5)  # retained bending modes, 1-based
WINDOW = 0.08  # test window, s
TRAIN_WINDOW = 0.4  # training release, s
OUTPUT_STEP = 1.0 / 64000.0  # 15.625 microseconds; every time step used is this divided by a power of two


def case(role, shares, signs, level=1.0, velocity=None):
    return {"role": role, "shares": shares, "signs": signs, "level": level, "velocity": velocity}


# Shares and signs are listed for modes 1, 3, 5.
CASES = {
    "A": case("training", (0.90, 0.10, 0.0), (1, 1, 1)),
    "B": case("training", (0.50, 0.50, 0.0), (1, 1, 1)),
    "Ap": case("training, large budget", (0.90, 0.10, 0.0), (1, 1, 1), 0.75),
    "Bp": case("training, large budget", (0.50, 0.50, 0.0), (1, 1, 1), 0.75),
    "V": case("setting selection", (0.80, 0.20, 0.0), (1, 1, 1)),
    "T1": case("held out", (0.70, 0.30, 0.0), (1, 1, 1)),
    "T2": case("held out", (0.25, 0.75, 0.0), (1, 1, 1)),
    "T3": case("held out", (0.70, 0.30, 0.0), (1, -1, 1)),
    # T4: half the level as strain energy, half as kinetic energy with the mode-3 sign reversed.
    "T4": case("held out", (0.70, 0.30, 0.0), (1, 1, 1), 0.5, velocity={"shares": (0.70, 0.30, 0.0), "signs": (1, -1, 1), "level": 0.5}),
    "T5a": case("held out", (0.70, 0.30, 0.0), (1, 1, 1), 0.5),
    "T5b": case("held out", (0.70, 0.30, 0.0), (1, 1, 1), 1.5),
    "T6": case("held out", (0.60, 0.20, 0.20), (1, 1, 1)),
}
# Only these may be integrated in time during Stage 0.
CONVERGENCE_CASES = ("A", "B", "Ap", "Bp", "V")


class Model:
    """The full finite element beam with its mass-normalised linear modes."""

    def __init__(self, n_elements=BASE_ELEMENTS, damped=True):
        mesh = geometry.generate_mesh(dim=1, L=LENGTH, n=n_elements)
        n_node = len(mesh.nodes)
        system = FESystem(mesh, elmod.Beam2DCorotational())
        system.assemble_stiffness(MAT)
        system.assemble_mass(DENSITY * AREA)
        system.assemble_damping(RayleighDamping(alpha=ALPHA if damped else 0.0, beta=BETA if damped else 0.0))
        system.fix_dofs([0, n_node - 1], [0, 1, 2])
        self.system, self.n_elements, self.n_node = system, n_elements, n_node
        self.free = np.asarray(system.free_dofs)
        self.M = np.asarray(system.M)
        self.C = np.asarray(system.C)
        frequencies, shapes = system.solve_modal(n_modes=5)
        shapes = shapes[:, :5].copy()
        for k in range(5):
            shapes[:, k] /= np.sqrt(shapes[:, k] @ self.M @ shapes[:, k])
        # Sign: positive midspan displacement for symmetric modes, positive quarter span for antisymmetric ones.
        mid, quarter = 3 * (n_elements // 2) + 1, 3 * (n_elements // 4) + 1
        for k in range(5):
            probe = mid if k % 2 == 0 else quarter
            shapes[:, k] *= np.sign(shapes[probe, k])
        self.frequencies = np.asarray(frequencies[:5])
        self.shapes = shapes
        index = [m - 1 for m in MODES]
        self.phi = shapes[:, index]
        self.lam = (2 * np.pi * self.frequencies[index])**2
        self.mid, self.quarter = mid, quarter

    def strain_energy(self, u):
        """Elastic energy of the corotational elements; u is one state or a stack of states."""
        u = np.atleast_2d(u)
        le = LENGTH / self.n_elements
        nodal = u.reshape(len(u), -1, 3)
        delta = np.diff(nodal, axis=1)
        dx, dy = le + delta[..., 0], delta[..., 1]
        extension = np.hypot(dx, dy) - le
        rotation = np.arctan2(dy, dx)
        left = nodal[:, :-1, 2] - rotation
        right = nodal[:, 1:, 2] - rotation
        energy = (0.5 * YOUNG * AREA / le * extension**2
                  + 2 * YOUNG * INERTIA / le * (left**2 + left * right + right**2)).sum(axis=1)
        return energy

    def internal_force(self, u):
        return np.asarray(self.system.assemble_internal_force(u, MAT))

    def tangent(self, u):
        return np.asarray(self.system.assemble_tangent_stiffness(u, MAT))

    def start_state(self, shares, signs, level, steps=6, max_iter=60):
        """Static equilibrium under modal loads M phi f with the requested linear modal energy shares and strain energy.

        Solves for displacement u, load amplitudes f and a scale k:
            F_int(u) = M phi f,   phi' M u = k d,   U(u) = level,   d_i = sign_i sqrt(share_i / lambda_i).
        """
        shares, signs = np.asarray(shares, float), np.asarray(signs, float)
        assert abs(shares.sum() - 1) < 1e-12
        d = signs * np.sqrt(shares / self.lam)
        free = self.free
        # The round-off floor of the assembled internal force rises as elements get shorter.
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
        return {"u": u, "q": q, "f": f, "energy": float(self.strain_energy(u)[0]), "shares": got, "signs": np.sign(q) * (shares > 0),
                "force_residual": float(e1), "iterations": history}

    def case_state(self, name):
        c = CASES[name]
        state = self.start_state(c["shares"], c["signs"], c["level"] * E0)
        v = np.zeros(self.system.n_dof)
        if c["velocity"]:
            vel = c["velocity"]
            # Mass-normalised modes: kinetic energy is half the sum of squared modal velocities.
            qdot = np.asarray(vel["signs"]) * np.sqrt(2 * vel["level"] * E0 * np.asarray(vel["shares"]))
            v = self.phi @ qdot
        state["v"] = v
        state["kinetic"] = float(0.5 * v @ self.M @ v)
        state["qdot"] = self.phi.T @ (self.M @ v)
        return state

    def release(self, u0, v0, duration, dt, tol=1e-5):
        """Unforced response. Returns times, displacement, Newmark velocity and wall time."""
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
        for n in range(len(rate)):  # average-acceleration Newmark relation
            v[n + 1] = rate[n] - v[n]
        return t, u, v, seconds


def mode_change(coarse, fine):
    """Per mode: RMS difference over peak reference value, and over the common energy scale (percent)."""
    rms = np.sqrt(np.mean((coarse - fine)**2, axis=0))
    return 100 * rms / np.max(np.abs(fine), axis=0)


def common_scale_change(coarse, fine, lam, level=E0):
    rms = np.sqrt(np.mean((coarse - fine)**2, axis=0))
    return 100 * np.sqrt(lam) * rms / np.sqrt(2 * level)
