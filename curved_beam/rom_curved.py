"""Reduced models M0, M1 and M3 of the curved-beam benchmark: data, fitting, integration and selection score.

Ported from benchmarks/mixture-benchmark/rom.py (same Polynomial, Reduced, integrator, M1 and M3 formulations).
Changes for the curved beam, fixed in stage1_settings.json before fitting: the basis is S1-S3; M1 ranges and load
limits are set per sign; static solves use curved.Model.static_load. Stage 1 may simulate training and selection
cases only.
"""
import itertools
import json
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc

import curved as C

STAGE1 = C.HERE / "results" / "stage1"
SETTINGS = json.loads((C.HERE / "stage1_settings.json").read_text(encoding="utf-8"))
DT = C.OUTPUT_STEP
EVALUATION_CAP = 3_000_000


# ---------------------------------------------------------------- polynomials (unchanged from the flat benchmark)
def terms(n, degrees):
    return [np.array(list(itertools.combinations_with_replacement(range(n), d)), dtype=int) for d in degrees]


def features(x, index):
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
        self.model = C.benchmark_model()
        free = self.model.free
        self.free = free
        self.M = self.model.M[np.ix_(free, free)]
        self.C = self.model.C[np.ix_(free, free)]
        self.K = self.model.K[np.ix_(free, free)]
        self.phi = self.model.phi[free]
        self.static_solves = 0
        self.force_evaluations = 0
        self.snapped = 0

    def static(self, load_free):
        u = self.model.static_load(load_free)
        self.static_solves += 1
        if u[self.model.mid] < -C.RISE * C.THICK:
            self.snapped += 1
            raise RuntimeError("static solution passed below the chord (snapped)")
        return u[self.free]

    def internal(self, u_free):
        u = np.zeros(self.model.system.n_dof)
        u[self.free] = u_free
        self.force_evaluations += 1
        return self.model.internal_force(u)[self.free]


# ---------------------------------------------------------------- reduced model (unchanged)
class Reduced:
    def __init__(self, name, basis, acceleration, field, n_coefficients):
        self.name, self.basis, self.acceleration, self.field, self.n_coefficients = name, basis, acceleration, field, n_coefficients

    def initial(self, full, u_free, v_free):
        projector = full.M @ self.basis
        return u_free @ projector, v_free @ projector

    def simulate(self, q0, v0, lam3, duration=C.WINDOW, load=None, rtol=SETTINGS["integration"]["rtol"]):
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


# ---------------------------------------------------------------- training information
def training_file(set_id, name):
    return dict(np.load(STAGE1 / "data" / f"set{set_id}_{name}.npz"))


def selection_reference():
    d = np.load(C.STAGE0 / "runs" / "V_n40_k3_w80_damped_tol1e-05.npz")
    return {"t": d["t"], "q": d["q_all"][:, d["sym_index"]], "midspan": d["midspan"]}


def static_ranges():
    """Per sign: 1.2 times the largest positive and the largest negative modal value in A, B (0.4 s) and V (80 ms).
    Returns (negative_ranges, positive_ranges), both positive numbers."""
    qs = [training_file("1", n)["q"] for n in ("A", "B")] + [selection_reference()["q"]]
    f = SETTINGS["ranges"]["factor"]
    return f * np.max([-q.min(axis=0) for q in qs], axis=0), f * np.max([q.max(axis=0) for q in qs], axis=0)


def polynomial_scale(ranges):
    neg, pos = ranges
    return np.maximum(neg, pos)


# ---------------------------------------------------------------- M1 implicit condensation and expansion
def load_limits(full, ranges):
    """Load amplitude at which each mode, loaded alone, reaches its range in each direction (prescribed-coordinate
    Newton, curved.Model.condensed). Returns (negative limits, positive limits) as positive numbers."""
    out, solves = [], 0
    for sign, rng_ in ((-1, ranges[0]), (1, ranges[1])):
        limits = []
        for i, target in enumerate(rng_):
            _, g = full.model.condensed([sign * target], phi=full.model.phi[:, [i]])
            limits.append(abs(float(g[0])))
            solves += 1
        out.append(np.array(limits))
    return tuple(out), solves


def m1_data(full, n_samples, seed, limits):
    neg, pos = limits
    unit = qmc.LatinHypercube(d=3, seed=seed).random(n_samples)
    loads = -neg + unit * (neg + pos)
    start = full.static_solves
    u = np.array([full.static(full.M @ (full.phi @ f)) for f in loads])
    q = u @ (full.M @ full.phi)
    theta = np.array([full.phi.T @ full.internal(x) for x in u]) - q * full.model.lam
    return {"q": q, "theta": theta, "u": u, "loads": loads, "static_solves": full.static_solves - start}


def build_m1(full, data, ranges, ridge):
    s = SETTINGS["M1"]
    scale = polynomial_scale(ranges)
    force = Polynomial(scale, s["force_orders"]).fit(data["q"], data["theta"], ridge)
    expansion = Polynomial(scale, s["expansion_orders"]).fit(data["q"], data["u"] - data["q"] @ full.phi.T, 0.0)
    c = full.phi.T @ full.C @ full.phi
    lam = full.model.lam
    model = Reduced("M1", full.phi, lambda q, v: -(c @ v) - lam * q - force(q),
                    lambda q, v: q @ full.phi.T + expansion(q), 3 * force.n_terms)
    model.parts = {"force": force, "expansion": expansion}
    return model


# ---------------------------------------------------------------- M3 from trajectories
def trajectory_samples(set_id, budget, skip, every, releases=None):
    q, v, a, u = [], [], [], []
    if releases is None:
        releases = [training_file(set_id, name) for name in SETTINGS["trajectory_sets"]["budgets"][budget]]
    for d in releases:
        qm, vm = d["q"], d["qdot"]
        acc = (-vm[4:] + 8 * vm[3:-1] - 8 * vm[1:-3] + vm[:-4]) / (12 * DT)
        index = np.arange(0, len(qm), every)
        index = index[(index >= max(2, round(skip / DT))) & (index < len(qm) - 2)]
        q.append(qm[index])
        v.append(vm[index])
        a.append(acc[index - 2])
        u.append(d["u"][index // every])
    return np.vstack(q), np.vstack(v), np.vstack(a), np.vstack(u)


def build_m3(full, set_id, budget, degree, skip, ridge, releases=None):
    s = SETTINGS["M3"]
    q, v, a, u = trajectory_samples(set_id, budget, skip, s["sample_every"], releases)
    qs, vs = np.abs(q).max(axis=0), np.abs(v).max(axis=0)
    x = np.hstack([q, v])
    dynamics = Polynomial(np.r_[qs, vs], range(1, degree + 1)).fit(x, a, ridge)
    mapping = Polynomial(np.r_[qs, vs], range(1, s["map_degree"] + 1)).fit(x, u[:, full.free], 0.0)
    model = Reduced("M3", full.phi, lambda q_, v_: dynamics(np.concatenate([q_, v_])),
                    lambda q_, v_: mapping(np.hstack([q_, v_])), 3 * dynamics.n_terms)
    model.parts = {"dynamics": dynamics, "map": mapping}
    return model


# ---------------------------------------------------------------- frozen models
def save_model(full, model, path):
    data = {"method": model.name, "basis": model.basis}
    if model.name in ("M0", "M1"):
        data["damping"] = model.basis.T @ full.C @ model.basis
        data["stiffness"] = np.diag(full.model.lam)
    for key, part in getattr(model, "parts", {}).items():
        data[f"{key}_scale"], data[f"{key}_degrees"], data[f"{key}_coefficients"] = part.scale, part.degrees, part.coefficients
    np.savez_compressed(path, **data)


def load_model(path):
    d = np.load(path)
    name, basis = str(d["method"]), d["basis"]

    def poly(key):
        return Polynomial(d[f"{key}_scale"], [int(x) for x in d[f"{key}_degrees"]], d[f"{key}_coefficients"])

    if name in ("M0", "M1"):
        c, k = d["damping"], d["stiffness"]
        if name == "M0":
            return Reduced(name, basis, lambda q, v: -(c @ v) - k @ q, lambda q, v: q @ basis.T, 0)
        force, expansion = poly("force"), poly("expansion")
        return Reduced(name, basis, lambda q, v: -(c @ v) - k @ q - force(q),
                       lambda q, v: q @ basis.T + expansion(q), basis.shape[1] * force.n_terms)
    dynamics, mapping = poly("dynamics"), poly("map")
    return Reduced(name, basis, lambda q, v: dynamics(np.concatenate([q, v])), lambda q, v: mapping(np.hstack([q, v])),
                   3 * dynamics.n_terms)


# ---------------------------------------------------------------- scoring on the selection case
def selection_start(full, model):
    states = np.load(C.STAGE0 / "start_states.npz")
    return model.initial(full, states["u_40_V"][full.free], np.zeros(len(full.free)))


def selection_score(full, model):
    reference = selection_reference()
    q0, v0 = selection_start(full, model)
    run = model.simulate(q0, v0, full.model.lam)
    result = {"status": run["status"], "seconds": run["seconds"], "evaluations": run["evaluations"],
              "coefficients": model.n_coefficients}
    if run["status"] != "ok":
        result.update(score=float("inf"), own=None, common=None)
        return result
    q = run["q"][:, :3]
    common = C.common_scale_change(q, reference["q"], full.model.lam)
    result.update(score=float(common.mean()), common=common.tolist(), own=C.mode_change(q, reference["q"]).tolist())
    return result
