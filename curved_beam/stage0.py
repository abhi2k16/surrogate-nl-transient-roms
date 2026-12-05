"""Stage 0 of the curved-beam benchmark (plan: "Stage P outcome and Stage 0 definitions").

  python stage0.py states   start states of every case on 40, 80, 160 elements (G5); static only
  python stage0.py runs     convergence, energy and G6 development releases on five processes (finished runs kept)
  python stage0.py gates    G2, G3, G4, G5, G6 and the antisymmetric check from saved results
  python stage0.py finer    ruling 3: the five convergence cases at 0.977 us and the 1.953 -> 0.977 us change

Only training, selection and development cases are integrated in time; held-out cases are refused.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import curved as C

RUNS = C.STAGE0 / "runs"
WORKERS = 5
MESHES = (40, 80, 160)
LIMIT = 0.05  # percent, gates G2 and G3


# ---------------- G5: start states ----------------
def states():
    C.STAGE0.mkdir(parents=True, exist_ok=True)
    alpha, beta = C.damping()
    report = {"rise_h_over_t": C.RISE, "E_c_J": C.E_C, "damping": {"zeta_at_S1_S2": C.ZETA, "alpha": alpha, "beta": beta},
              "meshes": {}}
    arrays = {}
    for ne in MESHES:
        m = C.benchmark_model(ne)
        omega = 2 * np.pi * m.frequencies
        entry = {"frequencies_hz": m.frequencies.tolist(), "symmetric": m.symmetric.tolist(),
                 "retained_1based": [k + 1 for k in m.sym_index],
                 "modal_damping_ratio": (alpha / (2 * omega) + beta * omega / 2).tolist(), "cases": {}}
        for name, spec in C.CASES.items():
            begun = time.perf_counter()
            s = C.case_state(m, name)
            target = np.asarray(spec["shares"])
            level = spec["level"] * C.E_C
            entry["cases"][name] = {
                "role": spec["role"], "target_shares": list(spec["shares"]), "signs": list(spec["signs"]),
                "achieved_shares": s["shares"].tolist(),
                "max_relative_share_error": float(np.max(np.abs(s["shares"] - target)[target > 0] / target[target > 0])),
                "unlisted_mode_share": float(np.sum(s["shares"][target == 0])),
                "sign_ok": bool(np.all(np.sign(s["q"])[target > 0] == np.asarray(spec["signs"])[target > 0])),
                "strain_energy_J": s["energy"], "level_error": abs(s["energy"] / level - 1),
                "modal_coordinates": s["q"].tolist(), "load_amplitudes": s["f"].tolist(), "force_residual": s["force_residual"],
                "midspan_over_thickness": float(s["u"][m.mid] / C.THICK), "seconds": time.perf_counter() - begun}
            arrays[f"u_{ne}_{name}"] = s["u"]
            print(ne, name, f"shares {np.round(s['shares'], 4)} level err {entry['cases'][name]['level_error']:.1e} "
                  f"mid/t {entry['cases'][name]['midspan_over_thickness']:.3f}", flush=True)
        report["meshes"][str(ne)] = entry
        print(ne, "Hz", np.round(m.frequencies[:6], 2), flush=True)
    np.savez_compressed(C.STAGE0 / "start_states.npz", **arrays)
    (C.STAGE0 / "states.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# ---------------- time histories ----------------
def run_name(j):
    return "{case}_n{ne}_k{level}_w{ms}_{damp}_tol{tol:.0e}".format(
        case=j["case"], ne=j["ne"], level=j["level"], ms=int(round(1000 * j["window"])),
        damp="damped" if j["damped"] else "undamped", tol=j["tol"])


def job(case, ne=40, level=2, window=C.WINDOW, damped=True, tol=1e-5):
    assert case in C.CONVERGENCE_CASES + C.DEVELOPMENT_CASES, f"{case} may not be integrated in Stage 0"
    return {"case": case, "ne": ne, "level": level, "window": window, "damped": damped, "tol": tol}


def n_steps(j):
    return round(j["window"] / C.OUTPUT_STEP) * 2**j["level"]


def execute(j):
    assert j["case"] in C.CONVERGENCE_CASES + C.DEVELOPMENT_CASES
    path = RUNS / (run_name(j) + ".npz")
    if path.exists():
        return run_name(j), "kept", 0.0
    m = C.benchmark_model(j["ne"], damped=j["damped"])
    state = C.case_state(m, j["case"])
    dt = C.OUTPUT_STEP / 2**j["level"]
    begun = time.perf_counter()
    try:
        t, u, v, seconds = m.release(state["u"], state["v"], j["window"], dt, tol=j["tol"])
    except RuntimeError as exc:
        (RUNS / (run_name(j) + ".failed.txt")).write_text(str(exc), encoding="utf-8")
        return run_name(j), "failed", time.perf_counter() - begun
    assert len(t) == n_steps(j) + 1
    pick = slice(None, None, 2**j["level"])
    projector = m.M @ m.shapes  # all twelve modes
    strain = np.concatenate([m.strain_energy(u[i:i + 20000]) for i in range(0, len(u), 20000)])
    kinetic = 0.5 * np.einsum("ni,ni->n", v @ m.M, v)
    mid_velocity = 0.5 * (v[1:] + v[:-1])
    dissipated = np.r_[0.0, np.cumsum(dt * np.einsum("ni,ni->n", mid_velocity @ m.C, mid_velocity))]
    residual = (strain + kinetic + dissipated - strain[0] - kinetic[0]) / (strain[0] + kinetic[0])
    data = {"t": t[pick], "q_all": u[pick] @ projector, "qdot_all": v[pick] @ projector, "strain": strain[pick],
            "kinetic": kinetic[pick], "dissipated": dissipated[pick], "residual_max": np.max(np.abs(residual)),
            "residual_final": residual[-1], "midspan": u[pick, m.mid], "quarter": u[pick, m.quarter],
            "midspan_min_all_steps": u[:, m.mid].min(), "seconds": seconds, "steps": len(t) - 1,
            "lam_all": (2 * np.pi * m.frequencies)**2, "sym_index": np.asarray(m.sym_index),
            "anti_index": np.asarray(m.anti_index)}
    if j["window"] > C.WINDOW:  # full fields of training releases, for Stage 1
        data["u"], data["v"] = u[pick], v[pick]
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(path)
    (RUNS / (run_name(j) + ".json")).write_text(json.dumps({**j, "dt_s": dt, "steps": len(t) - 1, "seconds": seconds}),
                                                encoding="utf-8")
    return run_name(j), "done", time.perf_counter() - begun


def main_jobs():
    jobs = []
    for case in C.CONVERGENCE_CASES:
        jobs += [job(case, level=k) for k in (0, 1, 2, 3)]
        jobs += [job(case, ne=ne, level=2) for ne in (80, 160)]
    for case in ("A", "B"):
        jobs += [job(case, level=k, window=C.TRAIN_WINDOW) for k in (2, 3)]
        jobs += [job(case, level=k, damped=False) for k in (2, 3)]
    jobs.append(job("B", level=2, tol=1e-7))
    jobs += [job(case, level=3) for case in C.DEVELOPMENT_CASES]
    return jobs


def runs(jobs=None):
    RUNS.mkdir(parents=True, exist_ok=True)
    jobs = main_jobs() if jobs is None else jobs
    cost = {40: 1.0, 80: 2.2, 160: 5.0}
    jobs.sort(key=lambda j: -n_steps(j) * cost[j["ne"]])
    begun = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(execute, j): j for j in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            name, status, seconds = future.result()
            print(f"[{count}/{len(jobs)}] {name}: {status} in {seconds:.0f} s (elapsed {time.perf_counter() - begun:.0f} s)",
                  flush=True)


def finer():
    """Stage 0 ruling 3: the five convergence cases at 0.977 us (level 4), then the 1.953 -> 0.977 us change."""
    runs([job(case, level=4) for case in C.CONVERGENCE_CASES])
    out, ok = {}, True
    for case in C.CONVERGENCE_CASES:
        r = compare(load(case, level=3), load(case, level=4))
        r["pass"] = bool(max(r["own_scale_pct"]) <= LIMIT)
        ok &= r["pass"]
        out[case] = r
        print(f"{case:3s} 1.953->0.977 us own scale % [S1 S2 S3]: {np.round(r['own_scale_pct'], 4).tolist()}  "
              f"common: {np.round(r['common_scale_pct'], 4).tolist()}  pass {r['pass']}", flush=True)
    out["all_pass"] = bool(ok)
    (C.STAGE0 / "finer_step_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("all five within 0.05%:", ok)


# ---------------- gates ----------------
def load(case, ne=40, level=2, ms=80, damped=True, tol="1e-05"):
    path = RUNS / f"{case}_n{ne}_k{level}_w{ms}_{'damped' if damped else 'undamped'}_tol{tol}.npz"
    return dict(np.load(path)) if path.exists() else None


def compare(coarse, fine):
    assert np.allclose(coarse["t"], fine["t"])
    s1, s2 = coarse["sym_index"][:3], fine["sym_index"][:3]
    q1, q2 = coarse["q_all"][:, s1], fine["q_all"][:, s2]
    lam = fine["lam_all"][s2]
    return {"own_scale_pct": C.mode_change(q1, q2).tolist(), "common_scale_pct": C.common_scale_change(q1, q2, lam).tolist(),
            "midspan_pct": float(C.mode_change(coarse["midspan"][:, None], fine["midspan"][:, None])[0])}


def antisymmetric(d):
    sym, anti = d["q_all"][:, d["sym_index"]], d["q_all"][:, d["anti_index"]]
    n = len(sym)
    quarter = max(n // 4, 1)
    peak_sym = np.abs(sym).max()
    early, late = np.abs(anti[:quarter]).max(), np.abs(anti[-quarter:]).max()
    return {"peak_ratio": float(np.abs(anti).max() / peak_sym), "first_quarter_ratio": float(early / peak_sym),
            "last_quarter_ratio": float(late / peak_sym), "growth_last_over_first": float(late / max(early, 1e-300))}


def gates():
    st = json.loads((C.STAGE0 / "states.json").read_text(encoding="utf-8"))
    out = {"limit_pct": LIMIT, "retained_1based": st["meshes"]["40"]["retained_1based"],
           "frequencies_hz_by_mesh": {ne: st["meshes"][ne]["frequencies_hz"][:6] for ne in st["meshes"]}}
    out["G5"] = {name: {k: c[k] for k in ("max_relative_share_error", "level_error", "sign_ok", "unlisted_mode_share",
                                          "midspan_over_thickness", "achieved_shares")}
                 for name, c in st["meshes"]["40"]["cases"].items()}
    out["G5_pass"] = all(v["max_relative_share_error"] < 0.01 and v["level_error"] < 0.01 and v["sign_ok"]
                         for v in out["G5"].values())
    ladder, mesh = {}, {}
    for case in C.CONVERGENCE_CASES:
        ladder[case] = {f"{k}-{k + 1}": compare(a, b) for k in range(4)
                        for a, b in [(load(case, level=k), load(case, level=k + 1))] if a and b}
        mesh[case] = {f"{c}-{f}_k2": compare(a, b) for c, f in ((40, 80), (80, 160))
                      for a, b in [(load(case, ne=c, level=2), load(case, ne=f, level=2))] if a and b}
    training = {case: compare(a, b) for case in ("A", "B")
                for a, b in [(load(case, level=2, ms=400), load(case, level=3, ms=400))] if a and b}
    a, b = load("B", level=2), load("B", level=2, tol="1e-07")
    tol = compare(a, b) if a and b else {}
    energy, timing, anti, snap = {}, {}, {}, {}
    limit = -C.RISE * C.THICK
    for path in sorted(RUNS.glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        d = dict(np.load(path))
        energy[path.stem] = {"max": float(d["residual_max"]), "final": float(d["residual_final"])}
        timing[path.stem] = {"seconds": float(d["seconds"]), "steps": int(d["steps"])}
        anti[path.stem] = antisymmetric(d)
        snap[path.stem] = {"midspan_min_over_t": float(d["midspan_min_all_steps"] / C.THICK),
                           "below_chord": bool(d["midspan_min_all_steps"] < limit)}
    out.update(G3_time_step=ladder, G2_mesh=mesh, training_window=training, tolerance=tol, G4_energy_residual=energy,
               antisymmetric=anti, G6_snap=snap, runs=timing, failed=[p.name for p in RUNS.glob("*.failed.txt")])
    out["G6_pass"] = not any(v["below_chord"] for v in snap.values())
    (C.STAGE0 / "gates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    fmt = lambda v: " ".join(f"{x:8.4f}" for x in v)
    print("G5 pass", out["G5_pass"], " frequencies by mesh", {k: np.round(v, 2).tolist() for k, v in out["frequencies_hz_by_mesh"].items()})
    print("G3 time step, own scale % [S1 S2 S3] | common scale % | midspan %")
    for case, rows in ladder.items():
        for pair, r in rows.items():
            print(f"  {case:3s} k{pair}: {fmt(r['own_scale_pct'])} | {fmt(r['common_scale_pct'])} | {r['midspan_pct']:.4f}")
    print("G2 mesh")
    for case, rows in mesh.items():
        for pair, r in rows.items():
            print(f"  {case:3s} {pair}: {fmt(r['own_scale_pct'])} | {fmt(r['common_scale_pct'])} | {r['midspan_pct']:.4f}")
    print("training window k2-k3", {c: np.round(r["own_scale_pct"], 4).tolist() for c, r in training.items()})
    print("tolerance", tol)
    print("G4 residual max:", max(e["max"] for e in energy.values()) if energy else None)
    for name in energy:
        print(f"  {name}: residual {energy[name]['max']:.2e}/{energy[name]['final']:.2e}  anti peak {anti[name]['peak_ratio']:.1e} "
              f"growth {anti[name]['growth_last_over_first']:.2g}  mid min/t {snap[name]['midspan_min_over_t']:.3f}  "
              f"{timing[name]['seconds']:.0f} s")
    print("G6 pass", out["G6_pass"], " failed runs", out["failed"])


if __name__ == "__main__":
    {"states": states, "runs": runs, "gates": gates, "finer": finer}[sys.argv[1]]()
