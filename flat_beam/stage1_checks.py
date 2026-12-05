"""Stage 1 implementation checks and training coverage. Run after the models are frozen.

Only training and selection cases are simulated. Held-out cases enter through their static start states alone
(training coverage); none is integrated in time. Pass criteria below were set when this file was written, before it was run.
"""
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

from rom_engine.nonlinear_rom import PolynomialModalROM

import common as C
import rom

OUT = rom.STAGE1 / "checks.json"
STATIC, FROZEN = rom.STAGE1 / "static", rom.STAGE1 / "frozen"
HELD_OUT = ("T1", "T2", "T3", "T4", "T5a", "T5b", "T6")


def check(results, name, value, limit, note):
    results[name] = {"value": float(value), "limit": limit, "pass": bool(value <= limit), "measure": note}
    print(f"{'PASS' if value <= limit else 'FAIL'} {name}: {value:.3g} (limit {limit}) - {note}", flush=True)


def linear_solution(full, q0, v0, t):
    """Exact damped linear modal response, mode by mode."""
    c = np.diag(full.phi.T @ full.C @ full.phi)
    w = np.sqrt(full.model.lam)
    zeta = c / (2 * w)
    wd = w * np.sqrt(1 - zeta**2)
    t = t[:, None]
    return np.exp(-zeta * w * t) * (q0 * np.cos(wd * t) + (v0 + zeta * w * q0) / wd * np.sin(wd * t))


def main():
    full = rom.Full()
    results = {}
    reference = rom.selection_reference()

    # 1. Integrator against the exact linear solution.
    m0 = rom.build_m0(full)
    q0, v0 = rom.selection_start(full, m0)
    run = m0.simulate(q0, v0, full.model.lam)
    exact = linear_solution(full, q0, v0, run["t"])
    # V starts with no velocity and no mode-5 displacement, so the comparison is over modes 1 and 3.
    check(results, "integrator_vs_exact_linear", np.max(np.abs(run["q"] - exact)[:, :2] / np.abs(exact).max(axis=0)[:2]), 1e-6,
          "largest difference over peak, linear modal model, modes 1 and 3, 80 ms")

    # 2. Linear model against the full model at a very small amplitude: 1% of the case A modal state, started as a pure modal
    # shape. (A static start state at a millionth of the base energy cannot meet the force tolerance because of round-off.)
    start_a = np.load(C.STAGE0 / "start_states.npz")["u_40_A"]
    small_q = 0.01 * (full.phi.T @ full.M @ start_a[full.free])
    state = {"u": full.model.phi @ small_q}
    t, u, v, _ = full.model.release(state["u"], np.zeros(full.model.system.n_dof), 0.01, C.OUTPUT_STEP / 8, tol=1e-5)
    pick = slice(None, None, 8)
    q_full = u[pick][:, full.free] @ (full.M @ full.phi)
    q0s, v0s = m0.initial(full, state["u"][full.free], np.zeros(len(full.free)))
    small = m0.simulate(q0s, v0s, full.model.lam, duration=0.01)
    check(results, "linear_model_vs_full_small_amplitude_pct", np.max(C.mode_change(small["q"][:, :2], q_full[:, :2])), 0.05,
          "modes 1 and 3, 10 ms, 1% of the case A modal state")

    # 3. Polynomial fit against the library implementation.
    d = dict(np.load(STATIC / "m1_small_1.npz"))
    ranges = np.load(STATIC / "ranges.npz")["ranges"]
    mine = rom.Polynomial(ranges, [2, 3]).fit(d["q"], d["theta"], 0.0)
    theirs = PolynomialModalROM(3).fit(d["q"] / ranges, d["theta"])
    check(results, "polynomial_vs_library", np.linalg.norm(mine(d["q"]) - theirs.force(d["q"] / ranges)) / np.linalg.norm(d["theta"]), 1e-8,
          "relative force difference on the same data")

    # 4. Recovery of a known polynomial force.
    rng = np.random.default_rng(5)
    for n in (3, 9):
        scale = np.ones(n)
        truth = rom.Polynomial(scale, [2, 3])
        truth.coefficients = rng.standard_normal((truth.n_terms, n))
        x = rng.uniform(-1, 1, (4 * truth.n_terms, n))
        fitted = rom.Polynomial(scale, [2, 3]).fit(x, truth(x), 0.0)
        check(results, f"known_force_recovery_{n}_coordinates", np.linalg.norm(fitted.coefficients - truth.coefficients) / np.linalg.norm(truth.coefficients),
              1e-8, "relative coefficient error, exact data")

    # 5. Trajectory methods on data from a known oscillator system (velocity-dependent term included for M3).
    w = np.sqrt(full.model.lam[:2])
    w = np.r_[w, np.sqrt(full.model.lam[2])]
    amplitude = np.array([5e-5, 8e-6, 2e-7])
    c = 0.01 * w

    def known(q, v, velocity_term):
        z = q / amplitude
        coupling = np.array([0.8 * z[0]**3 + 0.2 * z[0] * z[1]**2, 0.5 * z[1]**3 + 0.2 * z[0]**2 * z[1], 0.3 * z[2]**3 + 0.1 * z[0]**2 * z[2]])
        extra = velocity_term * z[0]**2 * v / w[0] * w
        return -(c * v) - w**2 * q - w**2 * amplitude * coupling - 0.02 * extra

    for method, velocity_term in (("M3", 1.0), ("M4", 0.0)):
        releases = []
        starts = [np.array([1, 0.6, 0.5]), np.array([-0.5, 1.0, -0.7]), np.array([0.7, -0.8, 0.9]), np.array([0.3, 0.4, -1.0])]
        times = np.arange(round(0.08 / rom.DT) + 1) * rom.DT
        for s in starts:
            out = solve_ivp(lambda t, y: np.r_[y[3:], known(y[:3], y[3:], velocity_term)], (0, times[-1]), np.r_[s * amplitude, 0 * w], method="DOP853",
                            t_eval=times, rtol=1e-11, atol=np.r_[1e-11 * amplitude, 1e-11 * amplitude * w])
            field = out.y[:3].T[::4] @ full.model.phi.T
            releases.append({"q": np.insert(out.y[:3].T, [1, 2], 0.0, axis=1), "qdot": np.insert(out.y[3:].T, [1, 2], 0.0, axis=1), "u": field})
        if method == "M3":
            fitted = rom.build_m3(full, None, None, 3, 0.0, 0.0, releases)
        else:
            fitted = rom.build_m4(full, None, None, 0.0, 0.0, releases)
        s = np.array([0.8, 0.5, 0.4]) * amplitude
        truth = solve_ivp(lambda t, y: np.r_[y[3:], known(y[:3], y[3:], velocity_term)], (0, times[-1]), np.r_[s, 0 * w], method="DOP853",
                          t_eval=times, rtol=1e-11, atol=np.r_[1e-11 * amplitude, 1e-11 * amplitude * w])
        got = fitted.simulate(s, 0 * w, full.model.lam)
        check(results, f"{method}_known_system_new_start_pct", np.max(C.mode_change(got["q"], truth.y[:3].T)) if got["status"] == "ok" else np.inf,
              0.01, "per-mode difference from a known system, start not used in fitting, 80 ms")

    # 6. Differenced accelerations against the full model's own accelerations.
    a = rom.training_file("1", "A")
    every = rom.SETTINGS["M3"]["sample_every"]
    index = np.arange(every * 3, len(a["q"]) - 4, every * 97)
    differenced = ((-a["qdot"][index + 2] + 8 * a["qdot"][index + 1] - 8 * a["qdot"][index - 1] + a["qdot"][index - 2]) / (12 * rom.DT))[:, [0, 2, 4]]
    exact = np.array([-full.phi.T @ (full.C @ a["v"][i // every, full.free] + full.internal(a["u"][i // every, full.free])) for i in index])
    check(results, "differenced_acceleration_pct", 100 * np.max(np.linalg.norm(differenced - exact, axis=0) / np.linalg.norm(exact, axis=0)), 0.5,
          "relative RMS difference on samples of release A")

    # 7. Fitted force of the frozen static models against the exact force.
    loads = (2 * np.random.default_rng(99).random((20, 3)) - 1) * np.load(STATIC / "ranges.npz")["load_limits"]
    u = np.array([full.static(full.M @ (full.phi @ f)) for f in loads])
    q = u @ (full.M @ full.phi)
    theta = np.array([full.phi.T @ full.internal(x) for x in u]) - q * full.model.lam
    for budget in ("small", "large"):
        errors = []
        for seed in rom.SETTINGS["static_seeds"]:
            force = np.load(FROZEN / f"M1_{budget}_{seed}.npz")
            poly = rom.Polynomial(force["force_scale"], [int(x) for x in force["force_degrees"]], force["force_coefficients"])
            errors.append(100 * np.max(np.linalg.norm(poly(q) - theta, axis=0) / np.linalg.norm(theta, axis=0)))
        check(results, f"M1_{budget}_static_force_error_pct", np.median(errors), 5.0, "20 new static loads, median over replicates, worst mode")

    releases = [rom.training_file("1", n)["u"][::50][:, full.free] for n in ("A", "B")]
    states = np.vstack(releases)
    for budget in ("small", "large"):
        errors = []
        for seed in rom.SETTINGS["static_seeds"]:
            d = np.load(FROZEN / f"M2_{budget}_{seed}.npz")
            basis = d["basis"]
            poly = rom.Polynomial(d["force_scale"], [int(x) for x in d["force_degrees"]], d["force_coefficients"])
            z = states @ (full.M @ basis)
            exact_force = np.array([basis.T @ full.internal(basis @ x) for x in z]) - z @ d["stiffness"]
            errors.append(100 * np.max(np.linalg.norm(poly(z) - exact_force, axis=0) / np.linalg.norm(exact_force, axis=0)))
        check(results, f"M2_{budget}_force_fit_error_pct", np.median(errors), 0.5, "against the projected full force at training-release states, worst coordinate")

    # 8. M2 against the exact projected model on the same basis (shows whether error comes from the fit or the basis).
    frozen = rom.load_model(FROZEN / "M2_large_1.npz")
    basis = frozen.basis
    damping = basis.T @ full.C @ basis
    projected = rom.Reduced("projected", basis, lambda p, r: -(damping @ r) - basis.T @ full.internal(basis @ p), None, 0)
    p0, r0 = rom.selection_start(full, projected)
    short = 0.004
    exact_run = projected.simulate(p0, r0, full.model.lam, duration=short, rtol=1e-8)
    fitted_run = frozen.simulate(p0, r0, full.model.lam, duration=short, rtol=1e-8)
    steps = round(short / rom.DT) + 1
    both = exact_run["status"] == "ok" and fitted_run["status"] == "ok"
    check(results, "M2_vs_projected_model_pct", np.max(C.mode_change(fitted_run["q"][:, :2], exact_run["q"][:, :2])) if both else np.inf, 0.5,
          "modes 1 and 3, first 4 ms of V")
    if both:
        results["M2_projected_vs_reference_4ms_own_pct"] = C.mode_change(exact_run["q"][:, :3], reference["q"][:steps]).tolist()

    # 9. In-sample reproduction and selection scores of every frozen model.
    reproduction = {}
    for path in sorted(FROZEN.glob("*.npz")):
        model = rom.load_model(path)
        entry = {"V": rom.selection_score(full, model)}
        for name in ("A", "B"):
            d = rom.training_file("1", name)
            start = np.load(C.STAGE0 / "start_states.npz")
            s0 = model.initial(full, start[f"u_40_{name}"][full.free], start[f"v_40_{name}"][full.free])
            run = model.simulate(*s0, full.model.lam)
            target = d["q"][:len(reference["t"]), :][:, [0, 2, 4]]
            entry[name] = {"status": run["status"], "own": C.mode_change(run["q"][:, :3], target).tolist() if run["status"] == "ok" else None,
                           "common": C.common_scale_change(run["q"][:, :3], target, full.model.lam).tolist() if run["status"] == "ok" else None}
        reproduction[path.stem] = entry
    results["reproduction"] = reproduction

    # 10. Training coverage of the held-out start states (static solutions only).
    ranges = np.load(STATIC / "ranges.npz")["ranges"]
    start = np.load(C.STAGE0 / "start_states.npz")
    coverage = {}
    chosen = json.loads((rom.STAGE1 / "selection.json").read_text(encoding="utf-8"))["chosen"]
    clouds = {}
    for budget in ("small", "large"):
        q, v, _, _ = rom.trajectory_samples("1", budget, 0.0, 4)
        qs, vs = np.abs(q).max(0), np.abs(v).max(0)
        clouds[budget] = (qs, vs, cKDTree(np.hstack([q / qs, v / vs])))
    for name in HELD_OUT:
        u0, v0 = start[f"u_40_{name}"][full.free], start[f"v_40_{name}"][full.free]
        q0, w0 = u0 @ (full.M @ full.phi), v0 @ (full.M @ full.phi)
        entry = {"static_range_ratio_modes": (np.abs(q0) / ranges).tolist()}
        for budget in ("small", "large"):
            nd = chosen[f"M2_{budget}"]["setting"]["dual_modes"]
            b = np.load(STATIC / f"m2_basis_{nd}.npz")
            entry[f"M2_{budget}_largest_dual_range_ratio"] = float(np.max(np.abs(u0 @ (full.M @ b["basis"]))[3:] / b["ranges"][3:]))
            qs, vs, tree = clouds[budget]
            entry[f"trajectory_{budget}"] = {"coordinate_ratio": np.r_[np.abs(q0) / qs, np.abs(w0) / vs].tolist(),
                                             "nearest_sample_distance": float(tree.query(np.r_[q0 / qs, w0 / vs])[0])}
        coverage[name] = entry
    results["coverage"] = coverage
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
