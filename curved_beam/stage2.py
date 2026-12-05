"""Stage 2: held-out evaluation of the frozen curved-beam models.

For each held-out case C1-C5, the full model is integrated at two time steps (1.953 and 3.906 us) on five worker
processes, and every frozen reduced model (21) is run once. The script reports reference checks (energy residual,
midspan above the chord, antisymmetric content), mode and field errors, training coverage with signed and absolute
reach, modal-energy shares at the start and end of the window, and the differences between methods that exceed the
resolution rule (five times the time-step change and the replicate spread).

Requires the Stage 1 freeze manifest to verify before and after the run. Runs that already have output files are kept.

Usage:   python stage2.py
Outputs: results/stage2/evaluation.json, reference/*.npz, reduced/*.json, results.json
"""
import json
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import curved as C
import freeze_manifest
import rom_curved as rom
import stage0

OUT = C.HERE / "results/stage2"
FROZEN = rom.STAGE1 / "frozen"
CASES = tuple(name for name, case in C.CASES.items() if case["role"] == "held out")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def reference(case, level):
    path = OUT / "reference" / f"{case}_k{level}.npz"
    if path.exists():
        return path.name, "kept"
    model = C.benchmark_model(40)
    with np.load(C.STAGE0 / "start_states.npz") as states:
        u0 = states[f"u_40_{case}"]
    dt = C.OUTPUT_STEP / 2**level
    t, u, v, seconds = model.release(u0, np.zeros_like(u0), C.WINDOW, dt)
    if len(t) != round(C.WINDOW / dt) + 1 or not np.isfinite(u).all() or not np.isfinite(v).all():
        raise RuntimeError(f"Incomplete or nonfinite FE result for {case}, level {level}")
    pick = slice(None, None, 2**level)
    strain = model.strain_energy(u)
    kinetic = 0.5 * np.einsum("ni,ni->n", v @ model.M, v)
    midpoint_v = (v[:-1] + v[1:]) / 2
    dissipated = np.r_[0.0, np.cumsum(dt * np.einsum("ni,ni->n", midpoint_v @ model.C, midpoint_v))]
    residual = (strain + kinetic + dissipated - strain[0]) / strain[0]
    projector = model.M @ model.shapes
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary, t=t[pick], u=u[pick], q_all=u[pick] @ projector, qdot_all=v[pick] @ projector,
        lam_all=(2 * np.pi * model.frequencies)**2, sym_index=np.asarray(model.sym_index),
        anti_index=np.asarray(model.anti_index), midspan=u[pick, model.mid], residual=residual[pick],
        residual_max=np.abs(residual).max(), residual_final=residual[-1],
        midspan_min_all_steps=u[:, model.mid].min(), seconds=seconds)
    temporary.replace(path)
    return path.name, f"{seconds:.0f} s"


def field_error(predicted, target):
    denominator = np.linalg.norm(target, axis=1).max()
    return float(100 * np.sqrt(np.mean(np.sum((predicted - target)**2, axis=1))) / denominator) if denominator > 0 else None


def coverage(training, test):
    low, high = training.min(axis=0), training.max(axis=0)
    test_low, test_high = test.min(axis=0), test.max(axis=0)
    scale = np.maximum(np.abs(low), np.abs(high))
    return [
        {"training_interval": [float(lo), float(hi)], "test_interval": [float(a), float(b)],
         "lower_exceeded": bool(a < lo), "upper_exceeded": bool(b > hi),
         "absolute_reach": float(max(abs(a), abs(b)) / d) if d > 0 else None}
        for lo, hi, a, b, d in zip(low, high, test_low, test_high, scale)]


def evaluate(case, model_path, full, fine, selection):
    output_path = OUT / "reduced" / f"{model_path.stem}__{case}.json"
    if output_path.exists():
        return json.loads(output_path.read_text(encoding="utf-8"))
    model = rom.load_model(model_path)
    zeros = np.zeros(len(full.free))
    q0, v0 = model.initial(full, fine["u"][0, full.free], zeros)
    run = model.simulate(q0, v0, full.model.lam)
    result = {k: run[k] for k in ("status", "seconds", "evaluations")}
    modes = fine["sym_index"][:3]
    q, v = fine["q_all"][:, modes], fine["qdot_all"][:, modes]
    parts = model_path.stem.split("_")
    if model.name == "M1":
        with np.load(rom.STAGE1 / "static" / f"m1_{parts[1]}_{parts[2]}.npz") as static:
            result["displacement_coverage"] = coverage(static["q"], q)
    elif model.name == "M3":
        setting = selection["_".join(parts[:2])]["setting"]
        trained_q, trained_v, _, _ = rom.trajectory_samples(
            parts[2], parts[1], setting["skip_s"], rom.SETTINGS["M3"]["sample_every"])
        result["displacement_coverage"] = coverage(trained_q, q)
        result["velocity_coverage"] = coverage(trained_v, v)
    if run["status"] == "ok":
        if not np.allclose(run["t"], fine["t"], rtol=0, atol=1e-11):
            raise RuntimeError(f"Time grids differ for {model_path.stem} on {case}")
        level = C.CASES[case]["level"] * C.E_C
        result["own_pct"] = C.mode_change(run["q"], q).tolist()
        result["common_pct"] = C.common_scale_change(run["q"], q, full.model.lam, level).tolist()
        predicted = model.field(run["q"][::4], run["v"][::4])
        target = fine["u"][::4, full.free]
        result["field_pct"] = {
            name: field_error(predicted[:, mask], target[:, mask])
            for name, mask in {"combined": np.isin(full.free % 3, [0, 1]),
                               "axial": full.free % 3 == 0, "transverse": full.free % 3 == 1}.items()}
    write_json(output_path, result)
    return result


def summarize_groups(scores, difference):
    groups = {}
    for name, result in scores.items():
        key = name.rsplit("_", 1)[0]
        groups.setdefault(key, []).append(result)
    summary = {}
    for key, runs in groups.items():
        ok = [r for r in runs if r["status"] == "ok"]
        summary[key] = {"completed": len(ok), "total": len(runs)}
        if not ok:
            continue
        for metric in ("own_pct", "common_pct"):
            vectors = np.array([r[metric] for r in ok])
            summary[key][metric] = {"median": np.median(vectors, axis=0).tolist(),
                                    "min": vectors.min(axis=0).tolist(), "max": vectors.max(axis=0).tolist()}
        summary[key]["median_field_pct"] = {
            name: statistics.median(r["field_pct"][name] for r in ok)
            for name in ("combined", "axial", "transverse")
            if all(r["field_pct"][name] is not None for r in ok)}
    resolved = []
    keys = sorted(k for k, s in summary.items() if s["completed"] == s["total"])
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            a, b = summary[left]["own_pct"], summary[right]["own_pct"]
            for mode, ref_change in enumerate(difference):
                gap = a["median"][mode] - b["median"][mode]
                spread = max(a["max"][mode] - a["min"][mode], b["max"][mode] - b["min"][mode])
                if abs(gap) > max(5 * ref_change, spread):
                    resolved.append({"mode": mode + 1, "lower_error": left if gap < 0 else right,
                                     "higher_error": right if gap < 0 else left, "gap_pct": abs(gap)})
    return summary, resolved


def main():
    if not freeze_manifest.verify():
        raise RuntimeError("Stage 1 freeze check failed")
    for name in ("reference", "reduced"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    inputs = {"stage1_manifest_sha256": freeze_manifest.sha(freeze_manifest.OUT),
              "evaluator_sha256": freeze_manifest.sha(Path(__file__)), "cases": list(CASES),
              "field_stride": 4, "fine_level": 3, "coarse_level": 2}
    spec = OUT / "evaluation.json"
    if spec.exists() and json.loads(spec.read_text(encoding="utf-8")) != inputs:
        raise RuntimeError("Stage 2 inputs changed since the run was defined")
    write_json(spec, inputs)
    print("Stage 2: 10 reference runs on five workers", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(reference, c, level) for level in (3, 2) for c in CASES]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[{i}/10] reference", *future.result(), flush=True)
    full = rom.Full()
    selection = json.loads((rom.STAGE1 / "selection.json").read_text(encoding="utf-8"))["chosen"]
    model_paths = sorted(FROZEN.glob("*.npz"))
    assert len(model_paths) == 21
    results = {}
    for case in CASES:
        with np.load(OUT / "reference" / f"{case}_k3.npz") as fine_file:
            fine = dict(fine_file)
        with np.load(OUT / "reference" / f"{case}_k2.npz") as coarse_file:
            coarse = dict(coarse_file)
        checks = stage0.compare(coarse, fine)
        results[case] = {"step_change": checks, "reference_gates": {}}
        for name, data in (("fine", fine), ("coarse", coarse)):
            residual = data["residual"]
            results[case]["reference_gates"][name] = {
                "energy_residual_max": float(data["residual_max"]),
                "energy_residual_final": float(data["residual_final"]),
                "energy_residual_first_last_window_mean": [float(residual[:640].mean()), float(residual[-640:].mean())],
                "midspan_min_over_thickness": float(data["midspan_min_all_steps"] / C.THICK),
                "above_chord": bool(data["midspan_min_all_steps"] > -C.RISE * C.THICK),
                "antisymmetric": stage0.antisymmetric(data)}
        if not results[case]["reference_gates"]["fine"]["above_chord"]:
            write_json(OUT / "results.json", results)
            raise RuntimeError(f"{case} crossed the chord in the fine reference")
        idx = fine["sym_index"][:3]
        modal_energy = fine["lam_all"][idx] * fine["q_all"][:, idx]**2 + fine["qdot_all"][:, idx]**2
        shares = modal_energy / modal_energy.sum(axis=1, keepdims=True)
        results[case]["mean_linear_modal_shares_first_last_10ms"] = [
            shares[fine["t"] <= 0.01].mean(axis=0).tolist(), shares[fine["t"] >= C.WINDOW - 0.01].mean(axis=0).tolist()]
        scores = {path.stem: evaluate(case, path, full, fine, selection) for path in model_paths}
        groups, resolved = summarize_groups(scores, checks["own_scale_pct"])
        results[case].update(groups=groups, resolved=resolved)
        write_json(OUT / "results.json", results)
        print(case, sum(r["status"] == "ok" for r in scores.values()), "/ 21 completed", flush=True)
    if not freeze_manifest.verify():
        raise RuntimeError("Stage 1 files changed during Stage 2")
    print("Stage 2 evaluation complete", flush=True)


if __name__ == "__main__":
    main()
