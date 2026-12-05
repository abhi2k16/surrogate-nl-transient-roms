"""Write stage1_settings.json for the curved beam: the Stage 1 settings fixed before any reduced model is fitted.

Same lists as the flat benchmark's stage1_settings.json for M1 and M3 (M2 and M4 not built, plan D1), with two stated
changes for the curved beam:
  - M1 ranges and load limits are set separately for each sign (1.2 x the largest positive and largest negative modal
    value in A, B (0.4 s) and V), because the curved beam needs different loads to reach +q and -q;
  - static solves use the curved model's Newton solver with the residual measured against |K0||u| + |load| (Stage P).
The training-set share shifts are the flat benchmark's values, applied to S2.
"""
import json

import curved as C

FLAT = C.HERE.parent / "mixture-benchmark" / "stage1_settings.json"


def main():
    path = C.HERE / "stage1_settings.json"
    assert not path.exists(), "settings are written once"
    flat = json.loads(FLAT.read_text(encoding="utf-8"))
    alpha, beta = C.damping()
    settings = {
        "written": "2026-12-04, before any reduced model was fitted",
        "reference": {"elements": 40, "time_step_s": C.OUTPUT_STEP / 8, "rise_h_over_t": C.RISE, "E_c_J": C.E_C,
                      "damping": {"zeta_at_S1_S2": C.ZETA, "alpha": alpha, "beta": beta}},
        "selection": {**flat["selection"], "score": "mean over S1, S2, S3 of common-scale error"},
        "ranges": {"factor": 1.2, "from": ["A (0.4 s)", "B (0.4 s)", "V (80 ms)"], "per_sign": True},
        "static_seeds": flat["static_seeds"],
        "static_solver": {"load_steps": 10, "residual": "relative to |K0||u| + |load|", "tol": 1e-9,
                          "snap_check": "midspan displacement above -h"},
        "M1": flat["M1"],
        "M3": flat["M3"],
        "trajectory_sets": {"S2_share_shift": flat["trajectory_sets"]["mode3_share_shift"],
                            "budgets": flat["trajectory_sets"]["budgets"]},
        "integration": flat["integration"],
    }
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
