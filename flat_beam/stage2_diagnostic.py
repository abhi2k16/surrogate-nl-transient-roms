"""POST-TEST diagnostic of the failed Stage 2 runs. Not part of the hashed evaluation; official results are untouched.

Written on 30 November 2026 after the held-out results were seen. It reruns the failed cases (and control cases) with the
integrator frozen at Stage 1 (`rom.Reduced.simulate` in the unchanged rom.py), which does not stop on a non-finite value
at a trial step, and it compares each model's acceleration at the start state with the full model's.
"""
import numpy

_blas = numpy.eye(200)
_blas @ _blas

import json

import numpy as np

import common as C
import rom
import stage2

OUT = stage2.STAGE2 / "diagnostic"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stage2.verify()
    full = rom.Full()
    start = np.load(C.STAGE0 / "start_states.npz")
    official = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (stage2.STAGE2 / "reduced").glob("*.json")}
    failed = sorted(k for k, r in official.items() if r["status"] != "ok")
    controls = [f"{m}__{c}" for m in ("M2_large_1", "M2_small_1") for c in ("T1", "T3", "T5b")] + ["M1_large_1__T4", "M3_large_1__T4"]
    runs = {}
    for key in failed + controls:
        name, case = key.split("__")
        model = rom.load_model(stage2.FROZEN / f"{name}.npz")
        ref = np.load(stage2.reference_path(case, "fine", False))
        lam = ref["lam"][stage2.MODE_COLUMNS]
        q0, v0 = model.initial(full, start[f"u_40_{case}"][full.free], start[f"v_40_{case}"][full.free])
        run = model.simulate(q0, v0, lam)
        entry = {"official": official[key]["status"], "stage1_integrator": run["status"], "evaluations": run["evaluations"]}
        if run["status"] == "ok":
            entry["modes"] = stage2.modal_measures(run["q"][:, :3], ref["q"][:, stage2.MODE_COLUMNS], lam, False)
            q4, v4 = run["q"][::stage2.FIELD_EVERY], run["v"][::stage2.FIELD_EVERY]
            entry["field"] = stage2.field_measures(model.field(q4, v4), ref["u"][:, full.free], full.free)
        if official[key]["status"] == "ok":
            entry["history_difference_from_official"] = [abs(a - b) for a, b in zip(entry["modes"]["history"], official[key]["modes"]["history"])]
        runs[key] = entry
        print(key, "official:", entry["official"], "| Stage 1 integrator:", entry["stage1_integrator"],
              np.round(entry["modes"]["history"], 4).tolist() if "modes" in entry else "", entry.get("history_difference_from_official", ""), flush=True)
    # Acceleration at the start state against the full model, modes 1, 3, 5.
    accelerations = {}
    for case in ("T1", "T4", "T6"):
        u0, v0 = start[f"u_40_{case}"][full.free], start[f"v_40_{case}"][full.free]
        exact = -full.phi.T @ (full.C @ v0 + full.internal(u0))
        accelerations[case] = {"full_model": exact.tolist()}
        for name in ("M0_none_0", "M1_large_1", "M2_large_1", "M3_large_1", "M3_small_1", "M4_large_1"):
            model = rom.load_model(stage2.FROZEN / f"{name}.npz")
            p, r = model.initial(full, u0, v0)
            accelerations[case][name] = np.asarray(model.acceleration(p, r))[:3].tolist()
        print(case, "start acceleration, full:", np.round(exact, 4).tolist())
        for name, value in accelerations[case].items():
            if name != "full_model":
                print("    ", name, np.round(value, 4).tolist())
    (OUT / "diagnostic.json").write_text(json.dumps({"post_test": True, "runs": runs, "start_accelerations": accelerations}, indent=1), encoding="utf-8")
    stage2.verify()


if __name__ == "__main__":
    main()
