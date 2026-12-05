"""Stage P timing (Stage P definition 6): one 80 ms release of case A shares at E_c at the chosen rise, with the flat
beam's step of 1.953 us and Rayleigh damping (0.5% at S1 and S2). Also reports the S1 response frequency from zero
crossings, for comparison with the linear S1 frequency, and the midspan displacement range (checks that the release
stays on its initial branch). The 0.4 s training release is estimated with the flat beam's measured ratio 5.07.
"""
import json

import numpy as np

from curved import OUTPUT_STEP, STAGEP, THICK, Model, rayleigh_for

sweep = json.loads((STAGEP / "sweep.json").read_text(encoding="utf-8"))
rise = sweep["chosen_h_over_t"]
assert rise is not None, "no rise met the selection rule"
row = sweep["per_rise"][str(rise)]
level = row["test_level_J"]

base = Model(rise)
m = Model(rise, damping=rayleigh_for(base))
state = m.start_state((0.9, 0.1, 0.0), (1, 1, 1), level)
dt = OUTPUT_STEP / 8
t, u, _, seconds = m.release(state["u"], np.zeros(m.system.n_dof), 0.08, dt)
q = (u @ m.M @ m.phi)
s1 = q[:, 0] - q[:, 0].mean()
crossings = np.where(np.diff(np.sign(s1)) != 0)[0]
freq = (len(crossings) - 1) / (2 * (t[crossings[-1]] - t[crossings[0]]))
mid = u[:, m.mid] / THICK
out = {"h_over_t": rise, "level_J": level, "dt_s": dt, "steps": len(t) - 1, "seconds_80ms": seconds,
       "estimated_seconds_0.4s": seconds * 3108.716230799997 / 612.611890900007,
       "S1_linear_hz": float(m.frequencies[m.sym_index[0]]), "S1_response_hz_zero_crossings": float(freq),
       "midspan_over_t_min": float(mid.min()), "midspan_over_t_max": float(mid.max()),
       "S1_mean_offset": float(q[:, 0].mean()), "start_shares": state["shares"].tolist(),
       "start_energy_J": state["energy"]}
(STAGEP / "timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
np.savez_compressed(STAGEP / "timing_release.npz", t=t, q=q, mid=mid)
print(json.dumps(out, indent=1))
