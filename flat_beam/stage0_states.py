"""Stage 0: element and energy check, gate G1 (frequencies) and gate G5 (start states). Static solves only."""
import json
import time

import numpy as np

import common as C

MESHES = (40, 80, 160)


def energy_gradient_check(model, u, h=1e-8):
    """The energy used for levels and balances must be the potential of the solver's internal force."""
    force = model.internal_force(u)[model.free]
    numeric = np.array([(model.strain_energy(u + h * e)[0] - model.strain_energy(u - h * e)[0]) / (2 * h)
                        for e in np.eye(model.system.n_dof)[model.free]])
    return float(np.linalg.norm(numeric - force) / np.linalg.norm(force))


def main():
    C.STAGE0.mkdir(parents=True, exist_ok=True)
    report = {"damping": {"zeta_at_modes_1_and_3": C.ZETA, "alpha": C.ALPHA, "beta": C.BETA}, "theory_hz": C.THEORY_HZ.tolist(), "meshes": {}}
    arrays = {}
    for ne in MESHES:
        model = C.Model(ne)
        entry = {"frequencies_hz": model.frequencies.tolist(),
                 "frequency_error_pct": (100 * (model.frequencies / C.THEORY_HZ - 1)).tolist(),
                 "modal_damping_ratio": (C.ALPHA / (4 * np.pi * model.frequencies) + C.BETA * np.pi * model.frequencies).tolist(),
                 "cases": {}}
        for name, spec in C.CASES.items():
            start = time.perf_counter()
            s = model.case_state(name)
            target = np.asarray(spec["shares"])
            share_error = float(np.max(np.abs(s["shares"] - target)[target > 0] / target[target > 0]))
            level = spec["level"] * C.E0
            info = {"role": spec["role"], "target_shares": list(spec["shares"]), "signs": list(spec["signs"]),
                    "achieved_shares": s["shares"].tolist(), "max_relative_share_error": share_error,
                    "unlisted_mode_share": float(np.sum(s["shares"][target == 0])),
                    "sign_ok": bool(np.all(np.sign(s["q"])[target > 0] == np.asarray(spec["signs"])[target > 0])),
                    "strain_energy_J": s["energy"], "level_error": abs(s["energy"] / level - 1),
                    "kinetic_energy_J": s["kinetic"], "modal_coordinates": s["q"].tolist(), "modal_velocities": s["qdot"].tolist(),
                    "load_amplitudes": s["f"].tolist(), "force_residual": s["force_residual"],
                    "midspan_over_thickness": float(s["u"][model.mid] / C.THICK),
                    "peak_deflection_over_thickness": float(np.max(np.abs(s["u"][1::3])) / C.THICK),
                    "seconds": time.perf_counter() - start}
            if name == "A":
                info["energy_gradient_relative_error"] = energy_gradient_check(model, s["u"])
            if spec["velocity"]:
                want = spec["velocity"]
                got = s["qdot"]**2 / np.sum(s["qdot"]**2)
                info["velocity_share_error"] = float(np.max(np.abs(got - want["shares"])))
                info["kinetic_level_error"] = abs(s["kinetic"] / (want["level"] * C.E0) - 1)
            entry["cases"][name] = info
            arrays[f"u_{ne}_{name}"], arrays[f"v_{ne}_{name}"] = s["u"], s["v"]
            print(ne, name, f"q={np.round(s['q'], 7)} share err {share_error:.1e} level err {info['level_error']:.1e} "
                  f"midspan/h {info['midspan_over_thickness']:.3f} ({info['seconds']:.1f} s)", flush=True)
        report["meshes"][str(ne)] = entry
        print(ne, "frequency error %", np.round(entry["frequency_error_pct"], 5), flush=True)
    np.savez_compressed(C.STAGE0 / "start_states.npz", **arrays)
    (C.STAGE0 / "states.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
