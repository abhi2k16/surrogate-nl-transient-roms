"""Stage 2 evaluator of the mixture benchmark (plan, Amendments 1 and 2).

Usage: stage2.py spec | dev | manifest | reference | reduced | timing | analyse
`spec`, `dev` and `manifest` touch no held-out case. The other commands refuse to run unless the Stage 2 manifest
exists and every file it lists is unchanged. `dev` runs the same code on the development case V and on a short
random load with an unused seed.
"""
import numpy

_blas = numpy.eye(200)
_blas @ _blas  # load the BLAS runtime before torch is imported, which otherwise aborts on a duplicate OpenMP library

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.integrate import solve_ivp

import common as C
import rom
from stage1_settings import pressure_load

STAGE2 = C.HERE / "results" / "stage2"
DEV = STAGE2 / "dev"
SPEC = C.HERE / "stage2_settings.json"
MANIFEST = STAGE2 / "manifest.json"
FROZEN = rom.STAGE1 / "frozen"
DT = C.OUTPUT_STEP
FREE = ("T1", "T2", "T3", "T4", "T5a", "T5b", "T6")
GROUPS = ["M0_none"] + [f"{m}_{b}" for m in ("M1", "M2", "M3", "M4") for b in ("small", "large")]
LEVELS_K = {"fine": 3, "coarse": 2}  # time step = OUTPUT_STEP / 2**k
FIELD_EVERY = 4
MODE_COLUMNS = [0, 2, 4]
EVALUATION_CAP = 3_000_000
NEAR_ZERO = 1e-3
ROM_WORKERS = 5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- specification
def write_spec():
    assert not SPEC.exists(), "the specification is written once"
    stage1 = rom.SETTINGS["T8"]
    forced = {}
    for level, sigma in enumerate(stage1["pressure_std_pa"], 1):
        for seed in stage1["phase_seeds"]:
            forced[f"T8_L{level}_s{seed}"] = {"level": level, "pressure_std_pa": sigma, "seed": seed, "duration_s": C.WINDOW}
    spec = {
        "written": "2026-11-30, before any held-out case was integrated",
        "freeze_manifest_sha256": sha(rom.STAGE1 / "freeze_manifest.json"),
        "free_cases": list(FREE), "forced_cases": forced,
        "forcing": {"frequencies_hz": [1, 500, 1], "amplitude": "pressure_std * sqrt(2/500) per cosine", "phases": "numpy default_rng(seed).uniform(0, 2 pi, 500)",
                    "phase_sha256": {str(s): hashlib.sha256(phases(s).tobytes()).hexdigest() for s in stage1["phase_seeds"]}, "start": "rest"},
        "reference_steps_s": {k: DT / 2**v for k, v in LEVELS_K.items()},
        "integration": {"method": "DOP853", "rtol": rom.SETTINGS["integration"]["rtol"], "free_atol": "as in Stage 1",
                        "forced_atol_scales": {"q": 1e-5, "v": "1e-5 * sqrt(lambda_1)"}, "evaluation_cap": EVALUATION_CAP},
        "failure": {"outcomes": ["numerical", "budget", "energy"], "free_energy_limit": "10 x model start value of summed modal energy, modes 1,3,5",
                    "forced_energy_limit": "10 x full-model (1.95 us) peak summed modal energy, same level and seed"},
        "measures": {"free_claim": ["history"], "forced_claim": ["history10", "rms80", "spectrum"],
                     "spectrum": "Hann, first 5120 samples, amplitude spectrum, relative L2 over 0-500 Hz inclusive (forcing-band spectral error)",
                     "near_zero_fraction": NEAR_ZERO, "difference_rule": "gap of medians > max(5 * reference change, larger replicate range); failures infinite"},
    }
    SPEC.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec["forced_cases"], indent=1))


def phases(seed):
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, 500)


class Pressure:
    """Band-limited random pressure history, identical for every solver and time step."""

    def __init__(self, sigma, seed):
        self.amplitude = sigma * np.sqrt(2 / 500)
        self.omega = 2 * np.pi * np.arange(1, 501)
        self.phase = phases(seed)

    def __call__(self, t):
        return self.amplitude * float(np.sum(np.cos(self.omega * t + self.phase)))

    def series(self, t):
        return np.concatenate([self.amplitude * np.cos(np.outer(chunk, self.omega) + self.phase).sum(axis=1)
                               for chunk in np.array_split(t, max(1, len(t) // 2000))])


def case_definition(case):
    if case.startswith("D"):  # development stand-in for a random-load case: unused seed
        return {"level": 1, "pressure_std_pa": rom.SETTINGS["T8"]["pressure_std_pa"][0], "seed": 999, "duration_s": 0.015}
    if case.startswith("T8"):
        return json.loads(SPEC.read_text(encoding="utf-8"))["forced_cases"][case]
    return None


# ---------------------------------------------------------------- full-model references
def reference_path(case, step, dev):
    return (DEV if dev else STAGE2) / "reference" / f"{case}_{step}.npz"


def run_reference(item):
    case, step, dev = item
    assert dev == (case == "V" or case.startswith("D"))
    path = reference_path(case, step, dev)
    if path.exists():
        return path.stem, "kept"
    model = C.Model()
    k = LEVELS_K[step]
    dt = DT / 2**k
    forced = case_definition(case)
    start = np.load(C.STAGE0 / "start_states.npz")
    n_dof = model.system.n_dof
    if forced:
        pressure = Pressure(forced["pressure_std_pa"], forced["seed"])
        shape = pressure_load(model)

        class Load:
            def force_at(self, t, n, npn):
                return shape * pressure(t)

        begun = time.perf_counter()
        t, u = C.solve_nonlinear_transient(model.system, C.MAT, Load(), forced["duration_s"], dt, beta=0.25, gamma=0.5,
                                           u0=np.zeros(n_dof), v0=np.zeros(n_dof), tol=1e-5, max_iter=40)
        seconds = time.perf_counter() - begun
        v = np.zeros_like(u)
        rate = 2.0 * np.diff(u, axis=0) / dt
        for n in range(len(rate)):
            v[n + 1] = rate[n] - v[n]
    else:
        t, u, v, seconds = model.release(start[f"u_40_{case}"], start[f"v_40_{case}"], C.WINDOW, dt)
    strain = np.concatenate([model.strain_energy(u[i:i + 20000]) for i in range(0, len(u), 20000)])
    kinetic = 0.5 * np.einsum("ni,ni->n", v @ model.M, v)
    mid = 0.5 * (v[1:] + v[:-1])
    dissipated = np.r_[0.0, np.cumsum(dt * np.einsum("ni,ni->n", mid @ model.C, mid))]
    work = np.zeros(len(t))
    if forced:
        force = pressure.series(t)
        work[1:] = np.cumsum(dt * 0.5 * (force[1:] + force[:-1]) * (mid @ shape))
        balance = strain + kinetic + dissipated - work
        residual = np.max(np.abs(balance)) / np.max(strain + kinetic + dissipated)
    else:
        balance = strain + kinetic + dissipated - strain[0] - kinetic[0]
        residual = np.max(np.abs(balance)) / (strain[0] + kinetic[0])
    projector = model.M @ model.shapes
    pick = slice(None, None, 2**k)
    t, u, v = t[pick], u[pick], v[pick]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, t=t, q=u @ projector, qdot=v @ projector, u=u[::FIELD_EVERY], seconds=seconds, residual=residual,
                        lam=(2 * np.pi * model.frequencies)**2)
    temporary.replace(path)
    return path.stem, f"done in {seconds:.0f} s, energy residual {residual:.1e}"


# ---------------------------------------------------------------- reduced models
def simulate(model, q0, v0, lam, duration, load, limit):
    """Integrate a frozen model with the Stage 1 integrator and classify any failure."""
    r, count = len(q0), [0]

    class Budget(Exception):
        pass

    def energy(y):
        return 0.5 * (y[r:r + 3] @ y[r:r + 3] + lam @ y[:3]**2)

    def rhs(t, y):
        count[0] += 1
        if count[0] > EVALUATION_CAP:
            raise Budget()
        a = model.acceleration(y[:r], y[r:])
        if load is not None:
            a = a + load(t)
        if not np.all(np.isfinite(a)):
            raise FloatingPointError("non-finite acceleration")
        return np.concatenate([y[r:], a])

    def runaway(t, y):
        return limit - energy(y)

    runaway.terminal = True
    times = np.arange(round(duration / DT) + 1) * DT
    rtol = rom.SETTINGS["integration"]["rtol"]
    if load is None:
        scale_q = max(np.linalg.norm(q0), 1e-8)
        scale_v = max(np.linalg.norm(v0), scale_q * np.sqrt(lam[0]))
    else:
        scale_q = 1e-5
        scale_v = scale_q * np.sqrt(lam[0])
    atol = np.r_[np.full(r, rtol * scale_q), np.full(r, rtol * scale_v)]
    begun = time.perf_counter()

    def failed(kind, detail, crossing=None):
        return {"status": kind, "detail": detail, "crossing_s": crossing, "evaluations": count[0], "seconds": time.perf_counter() - begun}

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            out = solve_ivp(rhs, (0.0, times[-1]), np.r_[q0, v0], method="DOP853", t_eval=times, rtol=rtol, atol=atol, events=runaway)
    except Budget:
        return failed("budget", "evaluation budget exhausted")
    except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
        return failed("numerical", f"{type(exc).__name__}: {exc}")
    if out.status == 1:
        return failed("energy", "energy limit exceeded", float(out.t_events[0][0]))
    if out.status != 0 or len(out.t) != len(times) or not np.all(np.isfinite(out.y)):
        return failed("numerical", out.message)
    return {"status": "ok", "q": out.y[:r].T, "v": out.y[r:].T, "evaluations": count[0], "seconds": time.perf_counter() - begun, "crossing_s": None}


_full = None


def full_model():
    global _full
    if _full is None:
        _full = rom.Full()
    return _full


# ---------------------------------------------------------------- measures
def hann_spectrum(q):
    n = 5120 if len(q) > 5120 else len(q) - 1
    window = np.hanning(n + 1)[:-1]  # periodic Hann window
    spectrum = np.abs(np.fft.rfft(window[:, None] * q[:n], axis=0))
    frequency = np.fft.rfftfreq(n, DT)
    return spectrum[frequency <= 500 + 1e-6], window.sum()


def modal_measures(q, ref, lam, forced):
    """Per-mode measures for modes 1, 3, 5. Relative values are None where the near-zero rule applies."""
    scale = np.sqrt(lam)
    common = np.sqrt(2 * C.E0)
    out = {}

    def relative(name, difference, denominator, absolute):
        weighted = scale * denominator
        small = weighted < NEAR_ZERO * weighted.max()
        out[name] = [None if small[i] else float(100 * difference[i] / denominator[i]) for i in range(3)]
        out[name + "_absolute"] = (100 * scale * absolute / common).tolist()

    if forced:
        n10 = min(len(ref), round(0.01 / DT) + 1)
        rms = np.sqrt(np.mean((q[:n10] - ref[:n10])**2, axis=0))
        relative("history10", rms, np.abs(ref[:n10]).max(axis=0), rms)
        s, s_ref = np.sqrt(np.mean(q**2, axis=0)), np.sqrt(np.mean(ref**2, axis=0))
        relative("rms80", np.abs(s - s_ref), s_ref, np.abs(s - s_ref))
        a, total = hann_spectrum(q)
        a_ref, _ = hann_spectrum(ref)
        gap = np.linalg.norm(a - a_ref, axis=0)
        relative("spectrum", gap, np.linalg.norm(a_ref, axis=0), 2 * gap / total)
    else:
        rms = np.sqrt(np.mean((q - ref)**2, axis=0))
        peak = np.abs(ref).max(axis=0)
        relative("history", rms, peak, rms)
        weighted = scale * peak
        small = weighted < NEAR_ZERO * weighted.max()
        out["common"] = (100 * scale * rms / common).tolist()
        out["peak_amplitude"] = [None if small[i] else float(100 * (np.abs(q[:, i]).max() / peak[i] - 1)) for i in range(3)]
        phase = []
        for i in range(3):
            def crossings(w):
                j = np.flatnonzero((w[:-1] <= 0) & (w[1:] > 0))
                return DT * (j - w[j] / (w[j + 1] - w[j]))

            c, c_ref = crossings(q[:, i]), crossings(ref[:, i])
            m = min(len(c), len(c_ref))
            if small[i] or m == 0 or len(c_ref) < 2:
                phase.append(None)
                continue
            cycles = (c[:m] - c_ref[:m]) / np.mean(np.diff(c_ref))
            phase.append({"max_cycles": float(np.abs(cycles).max()), "terminal_cycles": float(cycles[-1]), "crossings": len(c), "reference_crossings": len(c_ref)})
        out["phase"] = phase
    return out


def field_measures(u, u_ref, free):
    """Translational displacement errors: all, axial only and transverse only (percent of the largest reference norm)."""
    out = {}
    for name, offsets in (("field", (0, 1)), ("axial", (0,)), ("transverse", (1,))):
        columns = np.flatnonzero(np.isin(free % 3, offsets))
        difference = np.sum((u[:, columns] - u_ref[:, columns])**2, axis=1)
        out[name] = float(100 * np.sqrt(difference.mean()) / np.sqrt(np.sum(u_ref[:, columns]**2, axis=1).max()))
    return out


# ---------------------------------------------------------------- running the frozen models
def rom_path(name, case, dev, timing=False):
    return (DEV if dev else STAGE2) / ("timing" if timing else "reduced") / f"{name}__{case}.json"


def run_rom(item):
    name, case, dev, timing = item
    path = rom_path(name, case, dev, timing)
    if path.exists():
        return path.stem, "kept"
    full = full_model()
    model = rom.load_model(FROZEN / f"{name}.npz")
    ref = np.load(reference_path(case, "fine", dev))
    q_ref = ref["q"][:, MODE_COLUMNS]
    lam = ref["lam"][MODE_COLUMNS]
    forced = case_definition(case)
    r = model.basis.shape[1]
    if forced:
        pressure = Pressure(forced["pressure_std_pa"], forced["seed"])
        reduced_load = model.basis.T @ pressure_load(full.model)[full.free]
        q0, v0, duration = np.zeros(r), np.zeros(r), forced["duration_s"]
        load = lambda t: reduced_load * pressure(t)
        energy_ref = 0.5 * (ref["qdot"][:, MODE_COLUMNS]**2 + lam * q_ref**2).sum(axis=1)
        limit = 10 * float(energy_ref.max())
    else:
        start = np.load(C.STAGE0 / "start_states.npz")
        q0, v0 = model.initial(full, start[f"u_40_{case}"][full.free], start[f"v_40_{case}"][full.free])
        duration, load = C.WINDOW, None
        limit = 10 * float(0.5 * (v0[:3] @ v0[:3] + lam @ q0[:3]**2))
    run = simulate(model, q0, v0, lam, duration, load, limit)
    result = {"model": name, "case": case, **{k: run[k] for k in ("status", "evaluations", "seconds", "crossing_s")},
              "detail": run.get("detail"), "energy_limit": limit}
    if run["status"] == "ok" and not timing:
        result["modes"] = modal_measures(run["q"][:, :3], q_ref, lam, bool(forced))
        q4, v4 = run["q"][::FIELD_EVERY], run["v"][::FIELD_EVERY]
        field = model.field(q4, v4)
        result["field"] = field_measures(field, ref["u"][:, full.free], full.free)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return path.stem, f"{run['status']} in {run['seconds']:.0f} s"


def model_names():
    return sorted(p.stem for p in FROZEN.glob("*.npz"))


def pool_run(function, items, workers):
    begun = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, i) for i in items]
        for count, future in enumerate(as_completed(futures), 1):
            name, status = future.result()
            print(f"[{count}/{len(items)}] {name}: {status} (elapsed {time.perf_counter() - begun:.0f} s)", flush=True)


# ---------------------------------------------------------------- coverage
def coverage(full, cases, dev):
    """Test start values and test peaks relative to the largest value observed in each model's training data."""
    out = {}
    chosen = json.loads((rom.STAGE1 / "selection.json").read_text(encoding="utf-8"))["chosen"]
    start = np.load(C.STAGE0 / "start_states.npz")
    for group in GROUPS[1:]:
        method, budget = group.split("_")
        setting = chosen[group]["setting"]
        replicates = {}
        for s in rom.SETTINGS["static_seeds"]:
            if method == "M1":
                observed = np.abs(np.load(rom.STAGE1 / "static" / f"m1_{budget}_{s}.npz")["q"]).max(axis=0)
                basis = full.phi
            elif method == "M2":
                observed = np.abs(np.load(rom.STAGE1 / "static" / f"m2_{setting['dual_modes']}_{budget}_{s}.npz")["q"]).max(axis=0)
                basis = np.load(rom.STAGE1 / "static" / f"m2_basis_{setting['dual_modes']}.npz")["basis"]
            else:
                q, v, _, _ = rom.trajectory_samples(str(s), budget, setting["skip_s"], 4)
                observed = np.r_[np.abs(q).max(axis=0), np.abs(v).max(axis=0)]
                basis = full.phi
            replicates[s] = (observed, basis)
        for case in cases:
            ref = np.load(reference_path(case, "fine", dev))
            u = ref["u"][:, full.free]
            rows_start, rows_peak = [], []
            for s, (observed, basis) in replicates.items():
                projector = full.M @ basis
                if method in ("M1", "M2"):
                    along = np.abs(u @ projector).max(axis=0)
                    first = np.abs(start[f"u_40_{case}"][full.free] @ projector) if not case_definition(case) else np.zeros(basis.shape[1])
                else:
                    along = np.r_[np.abs(ref["q"][:, MODE_COLUMNS]).max(axis=0), np.abs(ref["qdot"][:, MODE_COLUMNS]).max(axis=0)]
                    if case_definition(case):
                        first = np.zeros(6)
                    else:
                        first = np.r_[np.abs(start[f"u_40_{case}"][full.free] @ projector), np.abs(start[f"v_40_{case}"][full.free] @ projector)]
                rows_start.append(first / observed)
                rows_peak.append(along / observed)
            rows_start, rows_peak = np.array(rows_start), np.array(rows_peak)
            out.setdefault(group, {})[case] = {"start_min": rows_start.min(axis=0).tolist(), "start_max": rows_start.max(axis=0).tolist(),
                                               "peak_min": rows_peak.min(axis=0).tolist(), "peak_max": rows_peak.max(axis=0).tolist()}
    return out


# ---------------------------------------------------------------- analysis
def analyse(dev):
    cases = ["V", "D1"] if dev else list(FREE) + list(json.loads(SPEC.read_text(encoding="utf-8"))["forced_cases"])
    full = full_model()
    out = {"cases": {}}
    for case in cases:
        forced = bool(case_definition(case))
        fine, coarse = np.load(reference_path(case, "fine", dev)), np.load(reference_path(case, "coarse", dev))
        q_ref, lam = fine["q"][:, MODE_COLUMNS], fine["lam"][MODE_COLUMNS]
        change = modal_measures(coarse["q"][:, MODE_COLUMNS], q_ref, lam, forced)
        entry = {"forced": forced, "reference_change": change,
                 "reference_field_change": field_measures(coarse["u"][:, full.free], fine["u"][:, full.free], full.free),
                 "energy_residual": {"fine": float(fine["residual"]), "coarse": float(coarse["residual"])},
                 "reference_seconds": {"fine": float(fine["seconds"]), "coarse": float(coarse["seconds"])},
                 "reference_peak_q": np.abs(q_ref).max(axis=0).tolist(), "basis_floor": {}, "groups": {}, "claims": []}
        u_ref = fine["u"][:, full.free]
        chosen = json.loads((rom.STAGE1 / "selection.json").read_text(encoding="utf-8"))["chosen"]
        dual = np.load(rom.STAGE1 / "static" / f"m2_basis_{chosen['M2_small']['setting']['dual_modes']}.npz")["basis"]
        for name, basis in (("modes 1,3,5", full.phi), ("modes plus dual modes", dual)):
            entry["basis_floor"][name] = field_measures(u_ref @ (full.M @ basis) @ basis.T, u_ref, full.free)
        measures = ["history10", "rms80", "spectrum"] if forced else ["history"]
        for group in GROUPS:
            names = [n for n in model_names() if n.rsplit("_", 1)[0] == group]
            runs = [json.loads(rom_path(n, case, dev).read_text(encoding="utf-8")) for n in names]
            ok = [r for r in runs if r["status"] == "ok"]
            g = {"replicates": len(runs), "failures": [{k: r[k] for k in ("model", "status", "crossing_s", "detail")} for r in runs if r["status"] != "ok"],
                 "measures": {}, "evaluations_median": float(np.median([r["evaluations"] for r in runs]))}
            for measure in measures + [m + "_absolute" for m in measures] + ([] if forced else ["common", "peak_amplitude"]):
                rows = []
                for i in range(3):
                    values = [(r["modes"][measure][i] if r["status"] == "ok" else float("inf")) for r in runs]
                    if any(v is None for v in values):
                        rows.append(None)
                        continue
                    rows.append({"median": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values))})
                g["measures"][measure] = rows
            if not forced:
                g["phase_max_cycles"] = [None if not ok or any(r["modes"]["phase"][i] is None for r in ok) else
                                         float(np.median([r["modes"]["phase"][i]["max_cycles"] for r in ok])) for i in range(3)]
            g["field"] = {k: (float(np.median([r["field"][k] for r in ok])) if ok else None) for k in ("field", "axial", "transverse")}
            entry["groups"][group] = g
        for measure in measures:
            for i, mode in enumerate((1, 3, 5)):
                delta = change[measure][i]
                if delta is None:
                    continue
                for a in GROUPS:
                    for b in GROUPS:
                        x, y = entry["groups"][a]["measures"][measure][i], entry["groups"][b]["measures"][measure][i]
                        if a == b or x is None or y is None:
                            continue
                        spread = max(np.inf if not np.isfinite(g["max"]) else g["max"] - g["min"] for g in (x, y))
                        gap = y["median"] - x["median"]
                        if np.isfinite(gap) and gap > 5 * delta and gap > spread:
                            entry["claims"].append({"measure": measure, "mode": mode, "lower": a, "higher": b, "gap": gap, "threshold": 5 * delta, "spread": spread})
        out["cases"][case] = entry
    out["coverage"] = coverage(full, cases, dev)
    target = (DEV if dev else STAGE2) / "results.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)
    return out


# ---------------------------------------------------------------- development test, manifest, held-out runs
def dev():
    DEV.mkdir(parents=True, exist_ok=True)
    pool_run(run_reference, [("D1", "fine", True), ("D1", "coarse", True)], 2)
    # V references come from Stage 0, converted to the Stage 2 layout by integrating again with full fields.
    pool_run(run_reference, [("V", "fine", True), ("V", "coarse", True)], 2)
    pool_run(run_rom, [(n, c, True, False) for n in model_names() for c in ("V", "D1")], ROM_WORKERS)
    out = analyse(True)
    frozen = json.loads((rom.STAGE1 / "frozen_scores.json").read_text(encoding="utf-8"))
    worst = 0.0
    for name, score in frozen.items():
        r = json.loads(rom_path(name, "V", True).read_text(encoding="utf-8"))
        assert r["status"] == "ok", (name, r)
        worst = max(worst, float(np.max(np.abs(np.array(r["modes"]["common"]) - np.array(score["common"])))))
    stage0 = np.load(C.STAGE0 / "runs" / "V_n40_k3_w80_damped_tol1e-05.npz")["q"]
    again = np.load(reference_path("V", "fine", True))["q"]
    print("V scores against Stage 1, largest absolute difference (percent):", worst)
    print("V reference against Stage 0, largest relative difference:", float(np.max(np.abs(again - stage0)) / np.max(np.abs(stage0))))
    q = np.load(reference_path("V", "fine", True))["q"][:, MODE_COLUMNS]
    lam = np.load(reference_path("V", "fine", True))["lam"][MODE_COLUMNS]
    same, scaled = modal_measures(q, q, lam, True), modal_measures(1.1 * q, q, lam, True)
    print("identical signals:", same["history10"], same["rms80"], same["spectrum"])
    print("signals scaled by 1.1:", scaled["rms80"], scaled["spectrum"])
    # A small random load: the linear model must match the full model.
    full = full_model()
    m0 = rom.load_model(FROZEN / "M0_none_0.npz")
    tiny = Pressure(rom.SETTINGS["T8"]["pressure_std_pa"][0] * 1e-2, 999)
    model = full.model
    shape = pressure_load(model)

    class Load:
        def force_at(self, t, n, npn):
            return shape * tiny(t)

    t, u = C.solve_nonlinear_transient(model.system, C.MAT, Load(), 0.01, DT / 8, beta=0.25, gamma=0.5, u0=np.zeros(model.system.n_dof),
                                       v0=np.zeros(model.system.n_dof), tol=1e-5, max_iter=40)
    q_full = u[::8] @ (model.M @ model.phi)
    reduced = m0.basis.T @ shape[full.free]
    run = simulate(m0, np.zeros(3), np.zeros(3), model.lam, 0.01, lambda s: reduced * tiny(s), np.inf)
    difference = 100 * np.sqrt(np.mean((run["q"] - q_full)**2, axis=0)) / np.abs(q_full).max(axis=0)
    print("small random load, linear model against full model, percent by mode:", difference)
    blow = simulate(m0, np.zeros(3), np.zeros(3), model.lam, 0.01, lambda s: reduced * tiny(s), 1e-30)
    print("energy-limit path:", blow["status"], blow["crossing_s"])
    print("claims on development cases:", {c: len(e["claims"]) for c, e in out["cases"].items()})


def write_manifest():
    assert not MANIFEST.exists()
    assert not (STAGE2 / "reference").exists() and not (STAGE2 / "reduced").exists()
    freeze = json.loads((rom.STAGE1 / "freeze_manifest.json").read_text(encoding="utf-8"))
    for files in freeze["files"].values():
        for name, digest in files.items():
            assert sha(C.HERE / name) == digest, f"frozen file changed: {name}"
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    assert spec["freeze_manifest_sha256"] == sha(rom.STAGE1 / "freeze_manifest.json")
    files = {name: sha(C.HERE / name) for name in ("stage2.py", "stage2_settings.json", "stage1_settings.json", "common.py", "rom.py",
                                                  "results/stage1/freeze_manifest.json", "results/stage0/start_states.npz")}
    files["plan"] = sha(C.HERE.parent.parent / "reports" / "Structural ROM benchmark plan.md")
    MANIFEST.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M"), "files": files}, indent=1), encoding="utf-8")
    print("freeze manifest verified; Stage 2 manifest", sha(MANIFEST)[:16])
    for name, digest in files.items():
        print(" ", digest[:16], name)


def verify():
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    for name, digest in files.items():
        path = C.HERE.parent.parent / "reports" / "Structural ROM benchmark plan.md" if name == "plan" else C.HERE / name
        assert sha(path) == digest, f"changed after the Stage 2 manifest: {name}"
    freeze = json.loads((rom.STAGE1 / "freeze_manifest.json").read_text(encoding="utf-8"))
    for group in freeze["files"].values():
        for name, digest in group.items():
            assert sha(C.HERE / name) == digest, f"frozen file changed: {name}"


def held_out_cases():
    return list(FREE) + list(json.loads(SPEC.read_text(encoding="utf-8"))["forced_cases"])


def main():
    command = sys.argv[1]
    if command == "spec":
        write_spec()
    elif command == "dev":
        dev()
    elif command == "manifest":
        write_manifest()
    else:
        verify()
        if command == "reference":
            items = [(c, s, False) for s in ("fine", "coarse") for c in held_out_cases()]
            pool_run(run_reference, items, 6)
        elif command == "reduced":
            pool_run(run_rom, [(n, c, False, False) for n in sorted(model_names(), key=lambda n: not n.startswith("M2")) for c in held_out_cases()], ROM_WORKERS)
        elif command == "timing":  # one replicate of each method-budget, one at a time on an otherwise idle machine
            names = [n for n in model_names() if n.endswith("_1") or n.startswith("M0")]
            for name in names:
                for case in held_out_cases():
                    print(*run_rom((name, case, False, True)), flush=True)
        else:
            assert command == "analyse"
            analyse(False)
        verify()


if __name__ == "__main__":
    main()
