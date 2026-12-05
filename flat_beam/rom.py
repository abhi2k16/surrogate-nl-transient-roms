"""Reduced models M0-M4 of the mixture benchmark: data, fitting, integration and selection score.

All settings come from stage1_settings.json. Stage 1 may simulate training and setting-selection cases only.
"""
import itertools
import json
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc

from fea_engine.nonlinear_solver import solve_nonlinear_static
from rom_engine.dual_modes import dual_modes

import common as C

STAGE1 = C.HERE / "results" / "stage1"
SETTINGS = json.loads((C.HERE / "stage1_settings.json").read_text(encoding="utf-8"))
DT = C.OUTPUT_STEP
EVALUATION_CAP = 3_000_000


# ---------------------------------------------------------------- polynomials
def terms(n, degrees):
    return [np.array(list(itertools.combinations_with_replacement(range(n), d)), dtype=int) for d in degrees]


def features(x, index):
    """Monomials of one state (1-D) or a stack of states (2-D)."""
    if x.ndim == 1:
        return np.concatenate([x[i].prod(axis=1) for i in index])
    return np.concatenate([x[:, i].prod(axis=2) for i in index], axis=1)


class Polynomial:
    """y = coefficients' monomials(x / scale), fitted by scaled ridge regression."""

    def __init__(self, scale, degrees, coefficients=None):
        self.scale, self.degrees = np.asarray(scale, float), list(degrees)
        self.index = terms(len(self.scale), self.degrees)
        self.coefficients = coefficients

    @property
    def n_terms(self):
        return sum(len(i) for i in self.index)

    def fit(self, x, y, ridge):
        a = features(x / self.scale, self.index)
        column = np.sqrt(np.mean(a**2, axis=0))
        column[column == 0] = 1.0
        a = a / column
        self.condition = float(np.linalg.cond(a)) if a.shape[0] >= a.shape[1] else float("inf")
        if ridge > 0:
            a = np.vstack([a, np.sqrt(ridge * len(x)) * np.eye(a.shape[1])])
            y = np.vstack([y, np.zeros((a.shape[1], y.shape[1]))])
        solution, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
        self.coefficients = solution / column[:, None]
        self.rank, self.samples = int(rank), int(len(x))
        return self

    def __call__(self, x):
        return features(x / self.scale, self.index) @ self.coefficients


# ---------------------------------------------------------------- full-model access
class Full:
    """The reference model with the static operations the reduced methods are allowed to use."""

    def __init__(self):
        self.model = C.Model()
        free = self.model.free
        self.free = free
        self.M = self.model.M[np.ix_(free, free)]
        self.C = self.model.C[np.ix_(free, free)]
        self.K = self.model.tangent(np.zeros(self.model.system.n_dof))[np.ix_(free, free)]
        self.phi = self.model.phi[free]
        self.static_solves = 0
        self.force_evaluations = 0

    def static(self, load_free):
        system = self.model.system
        system.F = np.zeros(system.n_dof)
        system.F[self.free] = load_free
        _, history = solve_nonlinear_static(system, C.MAT, n_steps=10, tol=1e-6, max_iter=40)
        self.static_solves += 1
        return history[-1, self.free]

    def internal(self, u_free):
        u = np.zeros(self.model.system.n_dof)
        u[self.free] = u_free
        self.force_evaluations += 1
        return self.model.internal_force(u)[self.free]


# ---------------------------------------------------------------- reduced model
class Reduced:
    """q'' = acceleration(q, q') + B' F(t) with the basis of the method; field(q, q') returns free-dof displacements."""

    def __init__(self, name, basis, acceleration, field, n_coefficients):
        self.name, self.basis, self.acceleration, self.field, self.n_coefficients = name, basis, acceleration, field, n_coefficients

    def initial(self, full, u_free, v_free):
        projector = full.M @ self.basis
        return u_free @ projector, v_free @ projector

    def simulate(self, q0, v0, lam3, duration=C.WINDOW, load=None, rtol=SETTINGS["integration"]["rtol"]):
        """Returns dict with t, q, v, status and wall time. load(t) gives the reduced force vector."""
        r = len(q0)
        count = [0]
        start_energy = 0.5 * (v0[:3] @ v0[:3] + lam3 @ q0[:3]**2)

        def rhs(t, y):
            count[0] += 1
            if count[0] > EVALUATION_CAP:
                raise OverflowError("evaluation cap")
            a = self.acceleration(y[:r], y[r:])
            if load is not None:
                a = a + load(t)
            return np.concatenate([y[r:], a])

        def runaway(t, y):
            return 10 * start_energy - 0.5 * (y[r:r + 3] @ y[r:r + 3] + lam3 @ y[:3]**2)

        runaway.terminal = True
        times = np.arange(round(duration / DT) + 1) * DT
        scale_q = max(np.linalg.norm(q0), 1e-8)
        scale_v = max(np.linalg.norm(v0), scale_q * np.sqrt(lam3[0]))
        atol = np.r_[np.full(r, rtol * scale_q), np.full(r, rtol * scale_v)]
        begun = time.perf_counter()
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                out = solve_ivp(rhs, (0.0, times[-1]), np.r_[q0, v0], method="DOP853", t_eval=times, rtol=rtol, atol=atol,
                                events=None if load is not None else runaway)
        except (OverflowError, FloatingPointError, ValueError) as exc:
            return {"status": f"failed: {exc}", "seconds": time.perf_counter() - begun, "evaluations": count[0]}
        seconds = time.perf_counter() - begun
        if out.status != 0 or len(out.t) != len(times) or not np.all(np.isfinite(out.y)):
            reason = "energy above 10 times start" if out.status == 1 else out.message
            return {"status": f"failed: {reason}", "seconds": seconds, "evaluations": count[0]}
        return {"status": "ok", "t": out.t, "q": out.y[:r].T, "v": out.y[r:].T, "seconds": seconds, "evaluations": count[0]}


# ---------------------------------------------------------------- M0
def build_m0(full):
    c = full.phi.T @ full.C @ full.phi
    lam = full.model.lam
    return Reduced("M0", full.phi, lambda q, v: -(c @ v) - lam * q, lambda q, v: q @ full.phi.T, 0)


# ---------------------------------------------------------------- training information shared by the methods
def training_file(set_id, name):
    return dict(np.load(STAGE1 / "data" / f"set{set_id}_{name}.npz"))


def selection_reference():
    d = np.load(C.STAGE0 / "runs" / "V_n40_k3_w80_damped_tol1e-05.npz")
    return {"t": d["t"], "q": d["q"][:, [0, 2, 4]], "midspan": d["midspan"]}


def static_ranges():
    """1.2 times the largest modal value in A and B (0.4 s) and V (80 ms)."""
    peaks = [np.abs(training_file("1", n)["q"][:, [0, 2, 4]]).max(axis=0) for n in ("A", "B")]
    peaks.append(np.abs(selection_reference()["q"]).max(axis=0))
    return SETTINGS["ranges"]["factor"] * np.max(peaks, axis=0)


# ---------------------------------------------------------------- M1 implicit condensation
def load_limits(full, ranges):
    """Load amplitude at which each mode, loaded alone, reaches its range (augmented Newton on u and the amplitude)."""
    limits, solves = [], 0
    for i, target in enumerate(ranges):
        shape = full.M @ full.phi[:, i]
        lam = full.model.lam[i]
        u, f = full.phi[:, i] * target, lam * target
        n = len(u)
        for _ in range(60):
            u_full = np.zeros(full.model.system.n_dof)
            u_full[full.free] = u
            r1 = full.model.internal_force(u_full)[full.free] - shape * f
            r2 = shape @ u - target
            if np.linalg.norm(r1) < 1e-6 * np.linalg.norm(shape * f) and abs(r2) < 1e-9 * target:
                break
            jac = np.zeros((n + 1, n + 1))
            jac[:n, :n] = full.model.tangent(u_full)[np.ix_(full.free, full.free)]
            jac[:n, n] = -shape
            jac[n, :n] = shape
            scale = 1.0 / np.abs(jac).max(axis=1)
            step = np.linalg.solve(jac * scale[:, None], -np.r_[r1, r2] * scale)
            u, f = u + step[:n], f + step[n]
        else:
            raise RuntimeError(f"load limit for mode {i} did not converge")
        limits.append(abs(f))
        solves += 1
    return np.array(limits), solves


def m1_data(full, n_samples, seed, limits):
    loads = (2 * qmc.LatinHypercube(d=3, seed=seed).random(n_samples) - 1) * limits
    start = full.static_solves
    u = np.array([full.static(full.M @ (full.phi @ f)) for f in loads])
    q = u @ (full.M @ full.phi)
    theta = np.array([full.phi.T @ full.internal(x) for x in u]) - q * full.model.lam
    return {"q": q, "theta": theta, "u": u, "loads": loads, "static_solves": full.static_solves - start}


def build_m1(full, data, ranges, ridge):
    s = SETTINGS["M1"]
    force = Polynomial(ranges, s["force_orders"]).fit(data["q"], data["theta"], ridge)
    expansion = Polynomial(ranges, s["expansion_orders"]).fit(data["q"], data["u"] - data["q"] @ full.phi.T, 0.0)
    c = full.phi.T @ full.C @ full.phi
    lam = full.model.lam
    model = Reduced("M1", full.phi, lambda q, v: -(c @ v) - lam * q - force(q),
                    lambda q, v: q @ full.phi.T + expansion(q), 3 * force.n_terms)
    model.parts = {"force": force, "expansion": expansion}
    return model


# ---------------------------------------------------------------- M2 enforced displacement with dual modes
def m2_basis(full, n_dual):
    amplitudes = [a * C.THICK for a in SETTINGS["M2"]["dual_load_mode1_peak_over_thickness"]]
    start = full.static_solves
    basis, info = dual_modes(full.K, full.M, full.phi, full.static, amplitudes, dominant=0, n_dual=n_dual)
    assert basis.shape[1] == 3 + n_dual, basis.shape
    assert np.allclose(basis.T @ full.M @ basis, np.eye(basis.shape[1]), atol=1e-8)
    return basis, full.static_solves - start, info


def m2_ranges(full, basis, bending):
    projector = full.M @ basis
    peaks = np.max([np.abs(training_file("1", n)["u"][:, full.free] @ projector).max(axis=0) for n in ("A", "B")], axis=0)
    return np.r_[bending, SETTINGS["ranges"]["factor"] * peaks[3:]]


def m2_data(full, basis, ranges, budget, seed):
    n_terms = sum(len(i) for i in terms(basis.shape[1], SETTINGS["M2"]["force_orders"]))
    n = SETTINGS["M2"]["budgets_times_terms"][budget] * n_terms
    q = (2 * np.random.default_rng(seed).random((n, basis.shape[1])) - 1) * ranges
    k = basis.T @ full.K @ basis
    theta = np.array([basis.T @ full.internal(basis @ x) for x in q]) - q @ k
    return {"q": q, "theta": theta, "force_evaluations": n}


def build_m2(full, basis, data, ranges, ridge):
    force = Polynomial(ranges, SETTINGS["M2"]["force_orders"]).fit(data["q"], data["theta"], ridge)
    c = basis.T @ full.C @ basis
    k = basis.T @ full.K @ basis
    model = Reduced("M2", basis, lambda q, v: -(c @ v) - k @ q - force(q), lambda q, v: q @ basis.T, basis.shape[1] * force.n_terms)
    model.parts = {"force": force}
    return model


# ---------------------------------------------------------------- M3 and M4 from trajectories
def trajectory_samples(set_id, budget, skip, every, releases=None):
    """Modal coordinates, velocities and fourth-order differenced accelerations, plus full fields at the same times."""
    q, v, a, u = [], [], [], []
    field_every = every
    if releases is None:
        releases = [training_file(set_id, name) for name in SETTINGS["trajectory_sets"]["budgets"][budget]]
    for d in releases:
        qm, vm = d["q"][:, [0, 2, 4]], d["qdot"][:, [0, 2, 4]]
        acc = (-vm[4:] + 8 * vm[3:-1] - 8 * vm[1:-3] + vm[:-4]) / (12 * DT)
        index = np.arange(0, len(qm), every)
        index = index[(index >= max(2, round(skip / DT))) & (index < len(qm) - 2)]
        q.append(qm[index])
        v.append(vm[index])
        a.append(acc[index - 2])
        u.append(d["u"][index // field_every])
    return np.vstack(q), np.vstack(v), np.vstack(a), np.vstack(u)


def _scales(q, v):
    return np.abs(q).max(axis=0), np.abs(v).max(axis=0)


def build_m3(full, set_id, budget, degree, skip, ridge, releases=None):
    s = SETTINGS["M3"]
    q, v, a, u = trajectory_samples(set_id, budget, skip, s["sample_every"], releases)
    qs, vs = _scales(q, v)
    x = np.hstack([q, v])
    dynamics = Polynomial(np.r_[qs, vs], range(1, degree + 1)).fit(x, a, ridge)
    mapping = Polynomial(np.r_[qs, vs], range(1, s["map_degree"] + 1)).fit(x, u[:, full.free], 0.0)
    model = Reduced("M3", full.phi, lambda q_, v_: dynamics(np.concatenate([q_, v_])),
                    lambda q_, v_: mapping(np.hstack([q_, v_])), 3 * dynamics.n_terms)
    model.parts = {"dynamics": dynamics, "map": mapping}
    return model


def build_m4(full, set_id, budget, skip, ridge, releases=None):
    s = SETTINGS["M4"]
    q, v, a, _ = trajectory_samples(set_id, budget, skip, s["sample_every"], releases)
    qs, vs = _scales(q, v)
    scale = np.r_[qs, vs]
    n_q = [i for i in terms(3, [1] + s["displacement_orders"])]
    q_terms = sum(len(i) for i in n_q)

    design = _m4_design(scale, n_q)
    matrix = design(q, v)
    column = np.sqrt(np.mean(matrix**2, axis=0))
    matrix = matrix / column
    target = a
    if ridge > 0:
        matrix = np.vstack([matrix, np.sqrt(ridge * len(q)) * np.eye(matrix.shape[1])])
        target = np.vstack([a, np.zeros((matrix.shape[1], 3))])
    coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0] / column[:, None]
    return _m4_model(full.phi, scale, n_q, coefficients)


def _m4_design(scale, index):
    qs, vs = scale[:3], scale[3:]

    def design(qq, vv):
        if qq.ndim == 1:
            return np.concatenate([features(qq / qs, index), vv / vs])
        return np.hstack([features(qq / qs, index), vv / vs])

    return design


def _m4_model(phi, scale, index, coefficients):
    design = _m4_design(scale, index)
    count = 3 * (sum(len(i) for i in index) + 3)
    model = Reduced("M4", phi, lambda q_, v_: design(q_, v_) @ coefficients, lambda q_, v_: q_ @ phi.T, count)
    model.parts = {"coefficients": coefficients, "scale": scale}
    return model


# ---------------------------------------------------------------- frozen models
def save_model(full, model, path):
    """Everything needed to run the fitted model again, without refitting."""
    data = {"method": model.name, "basis": model.basis}
    if model.name in ("M0", "M1", "M2"):
        data["damping"] = model.basis.T @ full.C @ model.basis
        data["stiffness"] = np.diag(full.model.lam) if model.name != "M2" else model.basis.T @ full.K @ model.basis
    for key, part in getattr(model, "parts", {}).items():
        if isinstance(part, Polynomial):
            data[f"{key}_scale"], data[f"{key}_degrees"], data[f"{key}_coefficients"] = part.scale, part.degrees, part.coefficients
        else:
            data[key] = part
    np.savez_compressed(path, **data)


def load_model(path):
    d = np.load(path)
    name, basis = str(d["method"]), d["basis"]

    def poly(key):
        return Polynomial(d[f"{key}_scale"], [int(x) for x in d[f"{key}_degrees"]], d[f"{key}_coefficients"])

    if name in ("M0", "M1", "M2"):
        c, k = d["damping"], d["stiffness"]
        if name == "M0":
            return Reduced(name, basis, lambda q, v: -(c @ v) - k @ q, lambda q, v: q @ basis.T, 0)
        force = poly("force")
        acceleration = lambda q, v: -(c @ v) - k @ q - force(q)
        if name == "M1":
            expansion = poly("expansion")
            return Reduced(name, basis, acceleration, lambda q, v: q @ basis.T + expansion(q), basis.shape[1] * force.n_terms)
        return Reduced(name, basis, acceleration, lambda q, v: q @ basis.T, basis.shape[1] * force.n_terms)
    if name == "M3":
        dynamics, mapping = poly("dynamics"), poly("map")
        return Reduced(name, basis, lambda q, v: dynamics(np.concatenate([q, v])), lambda q, v: mapping(np.hstack([q, v])), 3 * dynamics.n_terms)
    index = terms(3, [1] + SETTINGS["M4"]["displacement_orders"])
    return _m4_model(basis, d["scale"], index, d["coefficients"])


# ---------------------------------------------------------------- scoring on the selection case
def selection_start(full, model):
    states = np.load(C.STAGE0 / "start_states.npz")
    return model.initial(full, states["u_40_V"][full.free], states["v_40_V"][full.free])


def selection_score(full, model):
    reference = selection_reference()
    q0, v0 = selection_start(full, model)
    run = model.simulate(q0, v0, full.model.lam)
    result = {"status": run["status"], "seconds": run["seconds"], "evaluations": run["evaluations"], "coefficients": model.n_coefficients}
    if run["status"] != "ok":
        result.update(score=float("inf"), own=None, common=None)
        return result
    q = run["q"][:, :3]
    common = C.common_scale_change(q, reference["q"], full.model.lam)
    result.update(score=float(common.mean()), common=common.tolist(), own=C.mode_change(q, reference["q"]).tolist())
    return result
