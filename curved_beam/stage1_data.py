"""Stage 1: full-model training releases (sets 1-5 of A, B, A', B'; 0.4 s at the reference step 1.953 us).

Only training variants are integrated. Set 1 A and B are taken from Stage 0. Five processes; finished files are kept.
Saved: S1-S3 coordinates and velocities at every output step, all twelve modal coordinates, and full fields every
fourth output step.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import curved as C

DATA = C.HERE / "results" / "stage1" / "data"
LEVEL = 3
FIELD_EVERY = 4
NAMES = ("A", "B", "Ap", "Bp")
WORKERS = 5


def settings():
    return json.loads((C.HERE / "stage1_settings.json").read_text(encoding="utf-8"))


def training_definition(set_id, name):
    base = C.CASES[name]
    shift = settings()["trajectory_sets"]["S2_share_shift"][set_id][name.rstrip("p")]
    s2 = base["shares"][1] + shift
    return (1 - s2, s2, 0.0), base["signs"], base["level"]


def execute(item):
    set_id, name = item
    assert name in NAMES and set_id in "12345"
    path = DATA / f"set{set_id}_{name}.npz"
    if path.exists():
        return path.stem, "kept", 0.0
    begun = time.perf_counter()
    m = C.benchmark_model()
    projector = m.M @ m.shapes
    sym = np.asarray(m.sym_index)
    existing = C.STAGE0 / "runs" / f"{name}_n40_k{LEVEL}_w400_damped_tol1e-05.npz"
    shares, signs, level = training_definition(set_id, name)
    if set_id == "1" and existing.exists():
        d = np.load(existing)
        t, q_all, qdot_all, u, v = d["t"], d["q_all"], d["qdot_all"], d["u"], d["v"]
        seconds, source = float(d["seconds"]), "Stage 0"
    else:
        state = m.start_state(shares, signs, level * C.E_C)
        dt = C.OUTPUT_STEP / 2**LEVEL
        t, u, v, seconds = m.release(state["u"], np.zeros(m.system.n_dof), C.TRAIN_WINDOW, dt)
        pick = slice(None, None, 2**LEVEL)
        t, u, v = t[pick], u[pick], v[pick]
        q_all, qdot_all, source = u @ projector, v @ projector, "Stage 1"
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, t=t, q=q_all[:, sym], qdot=qdot_all[:, sym], q_all=q_all, u=u[::FIELD_EVERY],
                        v=v[::FIELD_EVERY], shares=np.asarray(shares), level=level, seconds=seconds, source=source)
    temporary.replace(path)
    return path.stem, f"done ({source}, solver {seconds:.0f} s)", time.perf_counter() - begun


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    items = [(s, n) for s in "12345" for n in NAMES]
    items.sort(key=lambda i: 0 if i[0] == "1" else 1)
    begun = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(execute, i) for i in items]
        for count, future in enumerate(as_completed(futures), 1):
            name, status, seconds = future.result()
            print(f"[{count}/{len(items)}] {name}: {status} (elapsed {time.perf_counter() - begun:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
