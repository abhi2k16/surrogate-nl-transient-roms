"""Stage 1 implementation checks and training coverage (curved beam). Run after the models are frozen.

Ported from the flat benchmark's stage1_checks.py (checks 1-7, 9, 10; M2/M4 checks dropped). Changes, set before this
file was run: check 2 uses 0.1% (not 1%) of the case-A modal state, because the curved beam's nonlinearity is
quadratic and grows linearly with amplitude; the known system of check 5 adds quadratic terms; check 10 reports
coverage per sign as well as by absolute value. Only training and selection cases are simulated; held-out cases enter
through their static start states alone.
"""
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

from rom_engine.nonlinear_rom import PolynomialModalROM

import curved as C
import rom_curved as rom

OUT = rom.STAGE1 / "checks.json"
STATIC, FROZEN = rom.STAGE1 / "static", rom.STAGE1 / "frozen"
HELD_OUT = ("C1", "C2", "C3", "C4", "C5")


def check(results, name, value, limit, note):
    results[name] = {"value": float(value), "limit": limit, "pass": bool(value <= limit), "measure": note}
    print(f"{'PASS' if value <= limit else 'FAIL'} {name}: {value:.3g} (limit {limit}) - {note}", flush=True)


def linear_solution(full, q0, v0, t):
    c = np.diag(full.phi.T @ full.C @ full.phi)
    w = np.sqrt(full.model.lam)
    zeta = c / (2 * w)
    wd = w * np.sqrt(1 - zeta**2)
    t = t[:, None]
    return np.exp(-zeta * w * t) * (q0 * np.cos(wd * t) + (v0 + zeta * w * q0) / wd * np.sin(wd * t))


def signed_ratio(x, neg, pos):
    """Per coordinate: x / pos if x >= 0, else |x| / neg."""
    return np.where(x >= 0, x / pos, -x / neg)


def main():
    full = rom.Full()
    results = {}
    states = np.load(C.STAGE0 / "start_states.npz")

    # 1. Integrator against the exact linear solution (V has no S3 start, so S1 and S2).
    m0 = rom.build_m0(full)
    q0, v0 = rom.selection_start(full, m0)
    run = m0.simulate(q0, v0, full.model.lam)
    exact = linear_solution(full, q0, v0, run["t"])
    check(results, "integrator_vs_exact_linear", np.max(np.abs(run["q"] - exact)[:, :2] / np.abs(exact).max(axis=0)[:2]), 1e-6,
          "largest difference over peak, linear modal model, S1 and S2, 80 ms")

    # 2. Linear model against the full model at 0.1% of the case-A modal state, started as a pure modal shape.
    small_q = 0.001 * (full.phi.T @ full.M @ states["u_40_A"][full.free])
    u0 = full.model.phi @ small_q
    t, u, v, _ = full.model.release(u0, np.zeros(full.model.system.n_dof), 0.01, C.OUTPUT_STEP / 8, tol=1e-5)
    q_full = u[::8][:, full.free] @ (full.M @ full.phi)
    s0 = m0.initial(full, u0[full.free], np.zeros(len(full.free)))
    small = m0.simulate(*s0, full.model.lam, duration=0.01)
    check(results, "linear_model_vs_full_small_amplitude_pct", np.max(C.mode_change(small["q"][:, :2], q_full[:, :2])), 0.05,
          "S1 and S2, 10 ms, 0.1% of the case-A modal state")

    # 3. Polynomial fit against the library implementation.
    d = dict(np.load(STATIC / "m1_small_1.npz"))
    r = np.load(STATIC / "ranges.npz")
    scale = rom.polynomial_scale((r["neg"], r["pos"]))
    mine = rom.Polynomial(scale, [2, 3]).fit(d["q"], d["theta"], 0.0)
    theirs = PolynomialModalROM(3).fit(d["q"] / scale, d["theta"])
    check(results, "polynomial_vs_library", np.linalg.norm(mine(d["q"]) - theirs.force(d["q"] / scale)) / np.linalg.norm(d["theta"]),
          1e-8, "relative force difference on the same data")

    # 4. Recovery of a known polynomial force.
    rng = np.random.default_rng(5)
    for n in (3, 9):
        truth = rom.Polynomial(np.ones(n), [2, 3])
        truth.coefficients = rng.standard_normal((truth.n_terms, n))
        x = rng.uniform(-1, 1, (4 * truth.n_terms, n))
        fitted = rom.Polynomial(np.ones(n), [2, 3]).fit(x, truth(x), 0.0)
        check(results, f"known_force_recovery_{n}_coordinates",
              np.linalg.norm(fitted.coefficients - truth.coefficients) / np.linalg.norm(truth.coefficients), 1e-8,
              "relative coefficient error, exact data")

    # 5. M3 on data from a known oscillator system with quadratic, cubic and velocity-dependent terms.
    w = np.sqrt(full.model.lam)
    amplitude = np.array([5e-5, 8e-6, 2e-7])
    c = 0.01 * w

    def known(q, v):
        z = q / amplitude
        quadratic = np.array([0.4 * z[0]**2, 0.3 * z[0] * z[1], 0.2 * z[0] * z[2]])
        cubic = np.array([0.8 * z[0]**3 + 0.2 * z[0] * z[1]**2, 0.5 * z[1]**3 + 0.2 * z[0]**2 * z[1], 0.3 * z[2]**3 + 0.1 * z[0]**2 * z[2]])
        extra = z[0]**2 * v / w[0] * w
        return -(c * v) - w**2 * q - w**2 * amplitude * (quadratic + cubic) - 0.02 * extra

    times = np.arange(round(0.08 / rom.DT) + 1) * rom.DT
    atol = np.r_[1e-11 * amplitude, 1e-11 * amplitude * w]
    releases = []
    for s in (np.array([1, 0.6, 0.5]), np.array([-0.5, 1.0, -0.7]), np.array([0.7, -0.8, 0.9]), np.array([0.3, 0.4, -1.0])):
        out = solve_ivp(lambda t_, y: np.r_[y[3:], known(y[:3], y[3:])], (0, times[-1]), np.r_[s * amplitude, 0 * w],
                        method="DOP853", t_eval=times, rtol=1e-11, atol=atol)
        releases.append({"q": out.y[:3].T, "qdot": out.y[3:].T, "u": out.y[:3].T[::4] @ full.model.phi.T})
    fitted = rom.build_m3(full, None, None, 3, 0.0, 0.0, releases)
    s = np.array([0.8, 0.5, 0.4]) * amplitude
    truth = solve_ivp(lambda t_, y: np.r_[y[3:], known(y[:3], y[3:])], (0, times[-1]), np.r_[s, 0 * w], method="DOP853",
                      t_eval=times, rtol=1e-11, atol=atol)
    got = fitted.simulate(s, 0 * w, full.model.lam)
    check(results, "M3_known_system_new_start_pct", np.max(C.mode_change(got["q"], truth.y[:3].T)) if got["status"] == "ok" else np.inf,
          0.01, "per-mode difference from a known system, start not used in fitting, 80 ms")

    # 6. Differenced accelerations against the full model's own accelerations.
    a = rom.training_file("1", "A")
    every = rom.SETTINGS["M3"]["sample_every"]
    index = np.arange(every * 3, len(a["q"]) - 4, every * 97)
    differenced = (-a["qdot"][index + 2] + 8 * a["qdot"][index + 1] - 8 * a["qdot"][index - 1] + a["qdot"][index - 2]) / (12 * rom.DT)
    exact = np.array([-full.phi.T @ (full.C @ a["v"][i // every, full.free] + full.internal(a["u"][i // every, full.free])) for i in index])
    check(results, "differenced_acceleration_pct", 100 * np.max(np.linalg.norm(differenced - exact, axis=0) / np.linalg.norm(exact, axis=0)),
          0.5, "relative RMS difference on samples of release A")

    # 7. Fitted force of the frozen M1 models against the exact force at 20 new static loads within the per-sign limits.
    unit = np.random.default_rng(99).random((20, 3))
    loads = -r["load_limit_neg"] + unit * (r["load_limit_neg"] + r["load_limit_pos"])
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

    # 9. In-sample reproduction (A, B) and selection scores of every frozen model.
    reference = rom.selection_reference()
    reproduction = {}
    for path in sorted(FROZEN.glob("*.npz")):
        model = rom.load_model(path)
        entry = {"V": rom.selection_score(full, model)}
        for name in ("A", "B"):
            target = rom.training_file("1", name)["q"][:len(reference["t"])]
            s0 = model.initial(full, states[f"u_40_{name}"][full.free], np.zeros(len(full.free)))
            run = model.simulate(*s0, full.model.lam)
            entry[name] = {"status": run["status"],
                           "own": C.mode_change(run["q"][:, :3], target).tolist() if run["status"] == "ok" else None,
                           "common": C.common_scale_change(run["q"][:, :3], target, full.model.lam).tolist() if run["status"] == "ok" else None}
        reproduction[path.stem] = entry
    results["reproduction"] = reproduction

    # 10. Training coverage of the held-out start states (static solutions only), by absolute value and per sign.
    neg, pos = r["neg"], r["pos"]
    coverage, clouds = {}, {}
    for budget in ("small", "large"):
        qq, vv, _, _ = rom.trajectory_samples("1", budget, 0.0, 4)
        qs, vs = np.abs(qq).max(0), np.abs(vv).max(0)
        clouds[budget] = (qq, vv, qs, vs, cKDTree(np.hstack([qq / qs, vv / vs])))
    for name in HELD_OUT:
        u0 = states[f"u_40_{name}"][full.free]
        q0 = u0 @ (full.M @ full.phi)
        entry = {"modal_coordinates": q0.tolist(), "M1_static_ratio_absolute": (np.abs(q0) / np.maximum(neg, pos)).tolist(),
                 "M1_static_ratio_signed": signed_ratio(q0, neg, pos).tolist()}
        for budget in ("small", "large"):
            qq, vv, qs, vs, tree = clouds[budget]
            entry[f"M3_{budget}"] = {"coordinate_ratio_absolute": (np.abs(q0) / qs).tolist(),
                                     "coordinate_ratio_signed": signed_ratio(q0, -qq.min(0), qq.max(0)).tolist(),
                                     "nearest_sample_distance": float(tree.query(np.r_[q0 / qs, np.zeros(3)])[0])}
        coverage[name] = entry
        print(name, "q0", np.round(q0, 8), "M1 signed", np.round(entry["M1_static_ratio_signed"], 3),
              "M3 large signed", np.round(entry["M3_large"]["coordinate_ratio_signed"], 3), flush=True)
    results["coverage"] = coverage
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
