"""Write stage1_settings.json: the Stage 1 settings list fixed before fitting (plan, Amendment 1)."""
import json

import numpy as np

import common as C


def pressure_load(model, pressure=1.0):
    """Consistent nodal load of a uniform transverse pressure on the beam (positive along +y)."""
    le, per_length = C.LENGTH / model.n_elements, pressure * C.WIDTH
    load = np.zeros(model.system.n_dof)
    for e in range(model.n_elements):
        a, b = 3 * e, 3 * (e + 1)
        load[[a + 1, b + 1]] += per_length * le / 2
        load[a + 2] += per_length * le**2 / 12
        load[b + 2] -= per_length * le**2 / 12
    return load


def forced_levels(model, frequencies, targets_over_thickness):
    """Pressure standard deviations giving the stated stationary midspan RMS under linear theory (no time integration)."""
    free = model.free
    mass, damping = model.M[np.ix_(free, free)], model.C[np.ix_(free, free)]
    stiffness = model.tangent(np.zeros(model.system.n_dof))[np.ix_(free, free)]
    load = pressure_load(model)[free]
    probe = int(np.flatnonzero(free == model.mid)[0])
    gain = np.array([np.linalg.solve(stiffness - (2 * np.pi * f)**2 * mass + 2j * np.pi * f * damping, load)[probe] for f in frequencies])
    mean_square = np.mean(np.abs(gain)**2)
    return [float(t * C.THICK / np.sqrt(mean_square)) for t in targets_over_thickness]


def main():
    path = C.HERE / "stage1_settings.json"
    assert not path.exists(), "settings are written once"
    model = C.Model()
    rng = np.random.default_rng(2026)
    shifts = rng.uniform(-0.05, 0.05, size=(4, 2))
    sets = {"1": {"A": 0.0, "B": 0.0}}
    sets.update({str(s + 2): {"A": float(shifts[s, 0]), "B": float(shifts[s, 1])} for s in range(4)})
    frequencies = list(range(1, 501))
    targets = [0.15, 0.30]
    settings = {
        "written": "2026-11-29, before any reduced model was fitted",
        "reference": {"elements": 40, "time_step_s": C.OUTPUT_STEP / 8, "damping_zeta": C.ZETA},
        "selection": {"case": "V", "window_s": C.WINDOW, "score": "mean over modes 1,3,5 of common-scale error", "aggregate": "median over replicates",
                      "failed_run_score": "infinity", "tie_fraction": 0.05, "tie_break": "fewer coefficients"},
        "ranges": {"factor": 1.2, "from": ["A (0.4 s)", "B (0.4 s)", "V (80 ms)"]},
        "static_seeds": [1, 2, 3, 4, 5],
        "M1": {"budgets": {"small": 30, "large": 60}, "force_orders": [2, 3], "ridge": [0, 1e-12, 1e-10, 1e-8, 1e-6], "expansion_orders": [2, 3]},
        "M2": {"dual_modes": [3, 4, 6], "dual_load_mode1_peak_over_thickness": [0.1, 0.5, 1.0], "budgets_times_terms": {"small": 2, "large": 4},
               "force_orders": [2, 3], "ridge": [0, 1e-12, 1e-10, 1e-8]},
        "M3": {"degree": [3, 5], "map_degree": 3, "skip_s": [0.0, 0.002, 0.005], "ridge": [0, 1e-12, 1e-10, 1e-8, 1e-6], "sample_every": 4},
        "M4": {"displacement_orders": [2, 3], "skip_s": [0.0, 0.002, 0.005], "ridge": [0, 1e-12, 1e-10, 1e-8, 1e-6], "sample_every": 4},
        "trajectory_sets": {"mode3_share_shift": sets, "budgets": {"small": ["A", "B"], "large": ["A", "B", "Ap", "Bp"]}},
        "integration": {"method": "DOP853", "rtol": 1e-10, "diverged": "non-finite or modal energy above 10 times the start value"},
        "T8": {"frequencies_hz": [1, 500, 1], "phase_seeds": [801, 802, 803], "midspan_rms_over_thickness_linear": targets,
               "pressure_std_pa": forced_levels(model, frequencies, targets), "start": "rest", "window_s": C.WINDOW},
    }
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(json.dumps({"sets": sets, "T8_pressure_std_pa": settings["T8"]["pressure_std_pa"]}, indent=1))


if __name__ == "__main__":
    main()
