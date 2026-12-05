"""Stage 0: evaluate gates G1-G5 from the saved states and runs. Reads results only; writes results/stage0/gates.json."""
import json

import numpy as np

import common as C

RUNS = C.STAGE0 / "runs"
LIMIT = 0.05  # percent, plan gates G2 and G3
COLUMNS = [0, 2, 4]  # modes 1, 3, 5; modes 2 and 4 stay zero by symmetry in these cases


def load(case, ne=40, level=2, ms=80, damped=True, tol="1e-05"):
    path = RUNS / f"{case}_n{ne}_k{level}_w{ms}_{'damped' if damped else 'undamped'}_tol{tol}.npz"
    return dict(np.load(path)) if path.exists() else None


def compare(coarse, fine):
    assert np.allclose(coarse["t"], fine["t"])
    q1, q2 = coarse["q"][:, COLUMNS], fine["q"][:, COLUMNS]
    lam = fine["lam"][COLUMNS]
    even = np.abs(fine["q"][:, [1, 3]]).max() / np.abs(q2).max()
    return {"own_scale_pct": C.mode_change(q1, q2).tolist(), "common_scale_pct": C.common_scale_change(q1, q2, lam).tolist(),
            "midspan_pct": float(C.mode_change(coarse["midspan"][:, None], fine["midspan"][:, None])[0]),
            "antisymmetric_over_symmetric_peak": float(even)}


def main():
    states = json.loads((C.STAGE0 / "states.json").read_text(encoding="utf-8"))
    out = {"limit_pct": LIMIT, "modes": [1, 3, 5]}
    out["G1_frequency_error_pct_40"] = states["meshes"]["40"]["frequency_error_pct"]
    cases = states["meshes"]["40"]["cases"]
    out["G5"] = {name: {k: c[k] for k in ("max_relative_share_error", "level_error", "sign_ok", "midspan_over_thickness",
                                          "peak_deflection_over_thickness", "achieved_shares", "modal_coordinates")} for name, c in cases.items()}
    ladder, mesh, energy, timing = {}, {}, {}, {}
    for case in C.CONVERGENCE_CASES:
        ladder[case] = {}
        for k in range(0, 8):
            a, b = load(case, level=k), load(case, level=k + 1)
            if a and b:
                ladder[case][f"{k}-{k + 1}"] = compare(a, b)
        mesh[case] = {}
        for coarse, fine in ((40, 80), (80, 160), (160, 320)):
            for k in (2, 3, 4):
                a, b = load(case, ne=coarse, level=k), load(case, ne=fine, level=k)
                if a and b:
                    mesh[case][f"{coarse}-{fine}_k{k}"] = compare(a, b)
    training = {}
    for case in ("A", "B"):
        a, b = load(case, level=2, ms=400), load(case, level=3, ms=400)
        if a and b:
            training[case] = {"2-3": compare(a, b)}
    tol = {}
    a, b = load("B", level=2), load("B", level=2, tol="1e-07")
    if a and b:
        tol = compare(a, b)
    for path in sorted(RUNS.glob("*.npz")):
        d = np.load(path)
        energy[path.stem] = {"max": float(d["residual_max"]), "final": float(d["residual_final"])}
        timing[path.stem] = {"seconds": float(d["seconds"]), "steps": int(d["steps"])}
    out.update(G3_time_step=ladder, G2_mesh=mesh, training_window=training, tolerance=tol, G4_energy_residual=energy, runs=timing,
               failed=[p.name for p in RUNS.glob("*.failed.txt")])
    (C.STAGE0 / "gates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    fmt = lambda v: " ".join(f"{x:9.4f}" for x in v)
    print("G1 frequency error % (modes 1-5)", np.round(out["G1_frequency_error_pct_40"], 5))
    print("G3 time step, own scale % [mode1 mode3 mode5] | common scale %")
    for case, rows in ladder.items():
        for pair, r in rows.items():
            print(f"  {case:3s} k{pair}: {fmt(r['own_scale_pct'])} | {fmt(r['common_scale_pct'])} | mid {r['midspan_pct']:.4f}")
    print("G2 mesh")
    for case, rows in mesh.items():
        for pair, r in rows.items():
            print(f"  {case:3s} {pair}: {fmt(r['own_scale_pct'])} | {fmt(r['common_scale_pct'])} | mid {r['midspan_pct']:.4f}")
    print("training window", {c: {p: (np.round(r["own_scale_pct"], 4).tolist(), np.round(r["common_scale_pct"], 4).tolist()) for p, r in v.items()} for c, v in training.items()})
    print("tolerance", tol)
    print("G4 residual")
    for name, e in energy.items():
        print(f"  {name}: max {e['max']:.2e} final {e['final']:.2e} | {timing[name]['seconds']:.0f} s / {timing[name]['steps']} steps")
    print("failed", out["failed"])
    parity = max(r["antisymmetric_over_symmetric_peak"] for v in ladder.values() for r in v.values()) if any(ladder.values()) else None
    print("largest antisymmetric/symmetric peak", parity)


if __name__ == "__main__":
    main()
