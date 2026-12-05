"""Stage 1: full-model training releases (sets 1-5 of A, B, A', B'; 0.4 s at the reference step).

Only training variants can be integrated here. The nominal A and B releases are taken from Stage 0.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common as C

DATA = C.HERE / "results" / "stage1" / "data"
LEVEL = 3  # time step = OUTPUT_STEP / 2**3
FIELD_EVERY = 4
NAMES = ("A", "B", "Ap", "Bp")


def settings():
    return json.loads((C.HERE / "stage1_settings.json").read_text(encoding="utf-8"))


def training_definition(set_id, name):
    base = C.CASES[name]
    shift = settings()["trajectory_sets"]["mode3_share_shift"][set_id][name.rstrip("p")]
    s3 = base["shares"][1] + shift
    return (1 - s3, s3, 0.0), base["signs"], base["level"]


def execute(item):
    set_id, name = item
    assert name in NAMES and set_id in "12345"
    path = DATA / f"set{set_id}_{name}.npz"
    if path.exists():
        return path.stem, "kept", 0.0
    begun = time.perf_counter()
    model = C.Model()
    projector = model.M @ model.shapes
    existing = C.STAGE0 / "runs" / f"{name}_n40_k{LEVEL}_w400_damped_tol1e-05.npz"
    shares, signs, level = training_definition(set_id, name)
    if set_id == "1" and existing.exists():
        d = np.load(existing)
        t, q, qdot, u, v, seconds, source = d["t"], d["q"], d["qdot"], d["u"], d["v"], float(d["seconds"]), "Stage 0"
    else:
        state = model.start_state(shares, signs, level * C.E0)
        dt = C.OUTPUT_STEP / 2**LEVEL
        t, u, v, seconds = model.release(state["u"], np.zeros(model.system.n_dof), C.TRAIN_WINDOW, dt)
        pick = slice(None, None, 2**LEVEL)
        t, u, v = t[pick], u[pick], v[pick]
        q, qdot, source = u @ projector, v @ projector, "Stage 1"
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, t=t, q=q, qdot=qdot, u=u[::FIELD_EVERY], v=v[::FIELD_EVERY], shares=np.asarray(shares),
                        level=level, seconds=seconds, source=source)
    temporary.replace(path)
    return path.stem, f"done ({source}, solver {seconds:.0f} s)", time.perf_counter() - begun


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    items = [(s, n) for s in "12345" for n in NAMES]
    items.sort(key=lambda i: 0 if i[0] == "1" else 1)  # nominal set first
    begun = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(execute, i) for i in items]
        for count, future in enumerate(as_completed(futures), 1):
            name, status, seconds = future.result()
            print(f"[{count}/{len(items)}] {name}: {status} (elapsed {time.perf_counter() - begun:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
