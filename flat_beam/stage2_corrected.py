"""POST-TEST work approved in Amendment 3. The original evaluator stage2.py and its results are not modified.

Usage: stage2_corrected.py manifest | verify | rerun | t6ref | t6rom | merge
The corrected evaluator differs from the original in one respect: a non-finite acceleration at a trial step is returned to
the adaptive solver, which rejects the step, instead of ending the run.
"""
import numpy

_blas = numpy.eye(200)
_blas @ _blas

import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.integrate import solve_ivp

import common as C
import rom
import stage2

POST = stage2.STAGE2 / "correction"
MANIFEST = POST / "manifest.json"
REPORTS = C.HERE.parent.parent / "reports"
CONTROLS = [f"{m}__{c}" for m in ("M2_large_1", "M2_small_1") for c in ("T1", "T3", "T5b")] + ["M1_large_1__T4", "M3_large_1__T4"]
AFFECTED = [f"M2_{b}_{i}__T4" for b in ("small", "large") for i in range(1, 6)]
ORIGINAL_SIMULATE = stage2.simulate
ORIGINAL_ROM_PATH = stage2.rom_path
ORIGINAL_REFERENCE_PATH = stage2.reference_path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corrected_simulate(model, q0, v0, lam, duration, load, limit):
    """stage2.simulate without the stop on a non-finite trial value; accepted states are still checked."""
    r, count = len(q0), [0]

    class Budget(Exception):
        pass

    def energy(y):
        return 0.5 * (y[r:r + 3] @ y[r:r + 3] + lam @ y[:3]**2)

    def rhs(t, y):
        count[0] += 1
        if count[0] > stage2.EVALUATION_CAP:
            raise Budget()
        a = model.acceleration(y[:r], y[r:])
        if load is not None:
            a = a + load(t)
        return np.concatenate([y[r:], a])

    def runaway(t, y):
        return limit - energy(y)

    runaway.terminal = True
    times = np.arange(round(duration / stage2.DT) + 1) * stage2.DT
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


# ---------------------------------------------------------------- manifest
def write_manifest():
    assert not POST.exists()
    stage2.verify()
    POST.mkdir()
    files = {"stage2_corrected.py": sha(C.HERE / "stage2_corrected.py"), "stage2.py": sha(C.HERE / "stage2.py"),
             "results/stage2/manifest.json": sha(stage2.MANIFEST), "results/stage2/results.json": sha(stage2.STAGE2 / "results.json"),
             "results/stage2/diagnostic/diagnostic.json": sha(stage2.STAGE2 / "diagnostic" / "diagnostic.json"),
             "amendment_3": sha(REPORTS / "Structural ROM benchmark Amendment 3.md")}
    official = {p.name: sha(p) for p in sorted((stage2.STAGE2 / "reduced").glob("*.json"))}
    MANIFEST.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M"), "post_test": True, "files": files, "official_run_files": official},
                                   indent=1), encoding="utf-8")
    print("post-test manifest", sha(MANIFEST)[:16])
    for name, digest in files.items():
        print(" ", digest[:16], name)


def check():
    stage2.verify()
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, digest in m["files"].items():
        path = REPORTS / "Structural ROM benchmark Amendment 3.md" if name == "amendment_3" else C.HERE / name
        assert sha(path) == digest, f"changed after the post-test manifest: {name}"
    for name, digest in m["official_run_files"].items():
        assert sha(stage2.STAGE2 / "reduced" / name) == digest, f"official run file changed: {name}"


# ---------------------------------------------------------------- corrected reruns
def run_in(item):
    """One frozen model on one held-out case with the corrected integrator, written to a post-test folder."""
    key, folder = item
    name, case = key.split("__")
    stage2.simulate = corrected_simulate
    stage2.rom_path = lambda n, c, dev, timing=False: POST / folder / f"{n}__{c}.json"
    return stage2.run_rom((name, case, False, False))


def pool(function, items, workers=5):
    with ProcessPoolExecutor(max_workers=workers) as p:
        for future in as_completed([p.submit(function, i) for i in items]):
            print(*future.result(), flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same_scores(a, b):
    return a["status"] == b["status"] and a["evaluations"] == b["evaluations"] and a["modes"] == b["modes"] and a["field"] == b["field"]


def verify_correction():
    check()
    pool(run_in, [(k, "verify") for k in CONTROLS + AFFECTED])
    diagnostic = read(stage2.STAGE2 / "diagnostic" / "diagnostic.json")["runs"]
    result = {"controls_identical_to_official": {}, "affected_against_diagnostic": {}}
    for key in CONTROLS:
        new, old = read(POST / "verify" / f"{key}.json"), read(stage2.STAGE2 / "reduced" / f"{key}.json")
        result["controls_identical_to_official"][key] = same_scores(new, old)
    for key in AFFECTED:
        new, old = read(POST / "verify" / f"{key}.json"), diagnostic[key]
        ok = new["status"] == "ok" and old["stage1_integrator"] == "ok"
        gap = None
        if ok:
            gap = max(abs(x - y) for x, y in zip(new["modes"]["history"], old["modes"]["history"]))
            gap = max(gap, abs(new["field"]["field"] - old["field"]["field"]))
        result["affected_against_diagnostic"][key] = {"status": new["status"], "largest_difference_percent": gap, "evaluations": new["evaluations"],
                                                      "diagnostic_evaluations": old["evaluations"]}
    result["passed"] = all(result["controls_identical_to_official"].values()) and all(
        v["status"] == "ok" and v["largest_difference_percent"] < 1e-6 for v in result["affected_against_diagnostic"].values())
    (POST / "verification.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("controls identical:", sum(result["controls_identical_to_official"].values()), "of", len(CONTROLS))
    print("affected: largest difference from diagnostic", max((v["largest_difference_percent"] or np.inf) for v in result["affected_against_diagnostic"].values()))
    print("PASSED" if result["passed"] else "FAILED")
    check()


def rerun():
    check()
    assert read(POST / "verification.json")["passed"], "verification did not pass"
    pool(run_in, [(k, "rerun") for k in AFFECTED])
    runs = {k: read(POST / "rerun" / f"{k}.json") for k in AFFECTED}
    print("rerun completed:", sum(r["status"] == "ok" for r in runs.values()), "of 10; identical to verification:",
          all(same_scores(r, read(POST / "verify" / f"{k}.json")) for k, r in runs.items() if r["status"] == "ok"))
    check()


# ---------------------------------------------------------------- T6 refinement
T6_DIR = POST / "t6_refinement"


def t6_reference():
    check()
    stage2.LEVELS_K["extra"] = 4
    stage2.reference_path = lambda case, step, dev: T6_DIR / f"{case}_{step}.npz"
    print(*stage2.run_reference(("T6", "extra", False)), flush=True)
    fine = np.load(ORIGINAL_REFERENCE_PATH("T6", "fine", False))
    finer = np.load(T6_DIR / "T6_extra.npz")
    columns = stage2.MODE_COLUMNS
    previous = C.mode_change(np.load(ORIGINAL_REFERENCE_PATH("T6", "coarse", False))["q"][:, columns], fine["q"][:, columns])
    change = C.mode_change(fine["q"][:, columns], finer["q"][:, columns])
    result = {"post_test": True, "step_s": stage2.DT / 16, "change_3.9_to_1.95_pct": previous.tolist(), "change_1.95_to_0.98_pct": change.tolist(),
              "observed_order": np.log2(previous / change).tolist(), "limit_pct": 0.05, "passed": bool(np.all(change <= 0.05)),
              "same_start_state": bool(np.array_equal(fine["q"][0], finer["q"][0])), "energy_residual": float(finer["residual"]),
              "seconds": float(finer["seconds"])}
    (T6_DIR / "gate.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    check()


def rescore_t6(name):
    """Regenerate one T6 history with the original evaluator, confirm the official score, then score against the finer run."""
    full = stage2.full_model()
    model = rom.load_model(stage2.FROZEN / f"{name}.npz")
    official = read(stage2.STAGE2 / "reduced" / f"{name}__T6.json")
    start = np.load(C.STAGE0 / "start_states.npz")
    q0, v0 = model.initial(full, start["u_40_T6"][full.free], start["v_40_T6"][full.free])
    old_ref = np.load(ORIGINAL_REFERENCE_PATH("T6", "fine", False))
    new_ref = np.load(T6_DIR / "T6_extra.npz")
    columns = stage2.MODE_COLUMNS
    lam = old_ref["lam"][columns]
    limit = 10 * float(0.5 * (v0[:3] @ v0[:3] + lam @ q0[:3]**2))
    assert abs(limit / official["energy_limit"] - 1) < 1e-12
    run = ORIGINAL_SIMULATE(model, q0, v0, lam, C.WINDOW, None, limit)
    assert run["status"] == official["status"] == "ok" and run["evaluations"] == official["evaluations"], (name, run["status"])

    def score(reference):
        q4, v4 = run["q"][::stage2.FIELD_EVERY], run["v"][::stage2.FIELD_EVERY]
        return (stage2.modal_measures(run["q"][:, :3], reference["q"][:, columns], lam, False),
                stage2.field_measures(model.field(q4, v4), reference["u"][:, full.free], full.free))

    modes, field = score(old_ref)
    assert modes == official["modes"] and field == official["field"], f"{name}: regenerated history does not reproduce the official score"
    T6_DIR.joinpath("histories").mkdir(exist_ok=True)
    np.savez_compressed(T6_DIR / "histories" / f"{name}.npz", q=run["q"], v=run["v"])
    modes, field = score(new_ref)
    result = {**official, "modes": modes, "field": field, "post_test": "scored against the 0.98 microsecond reference"}
    T6_DIR.joinpath("rescored").mkdir(exist_ok=True)
    (T6_DIR / "rescored" / f"{name}__T6.json").write_text(json.dumps(result), encoding="utf-8")
    return name, f"official score reproduced; mode 5 {official['modes']['history'][2]:.6g} -> {modes['history'][2]:.6g}"


def t6_rom():
    check()
    gate = read(T6_DIR / "gate.json")
    assert gate["passed"], "the T6 gate failed; no rescoring"
    names = [n for n in stage2.model_names() if read(stage2.STAGE2 / "reduced" / f"{n}__T6.json")["status"] == "ok"]
    pool(rescore_t6, names)
    print("rescored", len(names))
    check()


# ---------------------------------------------------------------- merged analysis
def merge():
    """Run the original, hashed analysis on a merged copy: official runs, the corrected T4 runs and, if the gate passed, T6."""
    check()
    merged = POST / "merged"
    assert not merged.exists()
    (merged / "reduced").mkdir(parents=True)
    (merged / "reference").mkdir()
    for p in (stage2.STAGE2 / "reduced").glob("*.json"):
        shutil.copyfile(p, merged / "reduced" / p.name)
    for p in (stage2.STAGE2 / "reference").glob("*.npz"):
        shutil.copyfile(p, merged / "reference" / p.name)
    replaced = []
    for key in AFFECTED:
        shutil.copyfile(POST / "rerun" / f"{key}.json", merged / "reduced" / f"{key}.json")
        replaced.append(key)
    gate = read(T6_DIR / "gate.json")
    if gate["passed"]:
        # The 1.95 us run becomes the coarse member and the 0.98 us run the reference.
        shutil.copyfile(stage2.STAGE2 / "reference" / "T6_fine.npz", merged / "reference" / "T6_coarse.npz")
        shutil.copyfile(T6_DIR / "T6_extra.npz", merged / "reference" / "T6_fine.npz")
        for p in (T6_DIR / "rescored").glob("*.json"):
            shutil.copyfile(p, merged / "reduced" / p.name)
            replaced.append(p.stem)
    stage2.STAGE2 = merged
    out = stage2.analyse(False)
    if not gate["passed"]:
        entry = out["cases"]["T6"]
        entry["claims"] = [c for c in entry["claims"] if c["mode"] != 5]
        (merged / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (merged / "replaced.json").write_text(json.dumps({"t6_gate_passed": gate["passed"], "replaced_runs": sorted(replaced)}, indent=1), encoding="utf-8")
    stage2.STAGE2 = POST.parent
    check()


if __name__ == "__main__":
    {"manifest": write_manifest, "verify": verify_correction, "rerun": rerun, "t6ref": t6_reference, "t6rom": t6_rom, "merge": merge}[sys.argv[1]]()
