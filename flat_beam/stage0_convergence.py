"""Stage 0: full-model time histories for gates G2 (mesh), G3 (time step) and G4 (energy).

Only training and setting-selection cases are integrated; held-out cases are refused.
Usage: stage0_convergence.py main | extra CASE:ELEMENTS:LEVEL[:WINDOW] ...
Finished runs are kept, so an interrupted call can be repeated.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common as C

RUNS = C.STAGE0 / "runs"
WORKERS = 6


def run_name(job):
    return "{case}_n{ne}_k{level}_w{ms}_{damp}_tol{tol:.0e}".format(
        case=job["case"], ne=job["ne"], level=job["level"], ms=int(round(1000 * job["window"])),
        damp="damped" if job["damped"] else "undamped", tol=job["tol"])


def job(case, ne=40, level=2, window=C.WINDOW, damped=True, tol=1e-5):
    assert case in C.CONVERGENCE_CASES, f"{case} is not a Stage 0 case"
    return {"case": case, "ne": ne, "level": level, "window": window, "damped": damped, "tol": tol}


def steps(j):
    return round(j["window"] / C.OUTPUT_STEP) * 2**j["level"]


def execute(j):
    assert j["case"] in C.CONVERGENCE_CASES
    path = RUNS / (run_name(j) + ".npz")
    if path.exists():
        return run_name(j), "kept", 0.0
    model = C.Model(j["ne"], damped=j["damped"])
    state = model.case_state(j["case"])
    dt = C.OUTPUT_STEP / 2**j["level"]
    begun = time.perf_counter()
    try:
        t, u, v, seconds = model.release(state["u"], state["v"], j["window"], dt, tol=j["tol"])
    except RuntimeError as exc:
        (RUNS / (run_name(j) + ".failed.txt")).write_text(str(exc), encoding="utf-8")
        return run_name(j), "failed", time.perf_counter() - begun
    assert len(t) == steps(j) + 1
    pick = slice(None, None, 2**j["level"])
    projector = model.M @ model.shapes
    strain = np.concatenate([model.strain_energy(u[i:i + 20000]) for i in range(0, len(u), 20000)])
    kinetic = 0.5 * np.einsum("ni,ni->n", v @ model.M, v)
    mid_velocity = 0.5 * (v[1:] + v[:-1])
    dissipated = np.r_[0.0, np.cumsum(dt * np.einsum("ni,ni->n", mid_velocity @ model.C, mid_velocity))]
    residual = (strain + kinetic + dissipated - strain[0] - kinetic[0]) / (strain[0] + kinetic[0])
    data = {"t": t[pick], "q": u[pick] @ projector, "qdot": v[pick] @ projector, "strain": strain[pick], "kinetic": kinetic[pick],
            "dissipated": dissipated[pick], "residual_max": np.max(np.abs(residual)), "residual_final": residual[-1],
            "midspan": u[pick, model.mid], "quarter": u[pick, model.quarter], "seconds": seconds, "steps": len(t) - 1,
            "lam": (2 * np.pi * model.frequencies)**2}
    if j["window"] > C.WINDOW:  # full fields of training releases, for model fitting in Stage 1
        data["u"], data["v"] = u[pick], v[pick]
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(path)
    (RUNS / (run_name(j) + ".json")).write_text(json.dumps({**j, "dt_s": dt, "steps": len(t) - 1, "seconds": seconds}), encoding="utf-8")
    return run_name(j), "done", time.perf_counter() - begun


def main_jobs():
    jobs = []
    for case in C.CONVERGENCE_CASES:
        jobs += [job(case, level=k) for k in (0, 1, 2, 3)]  # time-step ladder, 40 elements
        jobs += [job(case, ne=ne, level=2) for ne in (80, 160)]  # mesh ladder at the same step
    for case in ("A", "B"):
        jobs += [job(case, level=k, window=C.TRAIN_WINDOW) for k in (2, 3)]  # training window
        jobs += [job(case, level=k, damped=False) for k in (2, 3)]  # energy without damping
    jobs.append(job("B", level=2, tol=1e-7))  # solver tolerance
    return jobs


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "main":
        jobs = main_jobs()
    else:
        jobs = []
        for text in sys.argv[2:]:
            parts = text.split(":")
            jobs.append(job(parts[0], ne=int(parts[1]), level=int(parts[2]), window=float(parts[3]) if len(parts) > 3 else C.WINDOW))
    cost = {40: 1.0, 80: 2.2, 160: 5.0}
    jobs.sort(key=lambda j: -steps(j) * cost[j["ne"]])
    begun = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(execute, j): j for j in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            name, status, seconds = future.result()
            print(f"[{count}/{len(jobs)}] {name}: {status} in {seconds:.0f} s (elapsed {time.perf_counter() - begun:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
