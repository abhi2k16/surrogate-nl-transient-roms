"""Stage P gates G0 and G1 (plan, Section 3 and Stage P definitions 7).

G0: the new strain-energy routine. At several rises: zero internal force at the stress-free shape; linear stiffness
    equals the tangent at zero; the central-difference gradient of the strain energy equals the assembled internal
    force at random states (relative difference <= 1e-6).
G1: flat limit. At h = 0 the new code reproduces the archived flat-beam common.Model (frequencies, matrices, internal
    force, strain energy and a start-state displacement) to round-off.
"""
import importlib.util
import json

import numpy as np

import curved
from curved import HERE, STAGEP, THICK, Model

RISES = (0.5, 1.0, 2.0, 4.0, 8.0)
rng = np.random.default_rng(20261203)
out = {"G0": {}, "G1": {}}


def random_state(model, amplitude):
    """Random combination of the first twelve modes, scaled to a peak transverse displacement `amplitude`."""
    u = model.shapes @ rng.standard_normal(model.shapes.shape[1])
    return u * amplitude / np.max(np.abs(u[1::3]))


# ---------- G0 ----------
worst_gradient = 0.0
for rise in RISES:
    m = Model(rise)
    zero_force = float(np.linalg.norm(m.internal_force(np.zeros(m.system.n_dof))[m.free]))
    k0 = m.tangent(np.zeros(m.system.n_dof))[np.ix_(m.free, m.free)]
    kl = m.K[np.ix_(m.free, m.free)]
    k_diff = float(np.abs(k0 - kl).max() / np.abs(kl).max())
    grads = []
    for amp in (0.5 * THICK, 2 * THICK, 5 * THICK):
        for _ in range(3):
            u = random_state(m, amp)
            f = m.internal_force(u)[m.free]
            g = np.zeros(len(m.free))
            for j, dof in enumerate(m.free):
                h = 1e-6 * max(np.abs(u).max(), 1e-9) if dof % 3 != 2 else 1e-6 * max(np.abs(u[2::3]).max(), 1e-9)
                up, um = u.copy(), u.copy()
                up[dof] += h
                um[dof] -= h
                g[j] = (m.strain_energy(up)[0] - m.strain_energy(um)[0]) / (2 * h)
            grads.append(float(np.linalg.norm(g - f) / np.linalg.norm(f)))
    worst_gradient = max(worst_gradient, max(grads))
    out["G0"][f"h/t={rise}"] = {"zero_state_force_N": zero_force, "K_vs_tangent_at_zero": k_diff,
                                "gradient_vs_force_max": max(grads), "gradient_vs_force_all": grads}
    print(f"G0 h/t={rise}: |F(0)|={zero_force:.1e}  K-K_T(0)={k_diff:.1e}  max grad err={max(grads):.2e}")
out["G0"]["pass"] = bool(worst_gradient <= 1e-6 and all(
    v["zero_state_force_N"] < 1e-9 and v["K_vs_tangent_at_zero"] < 1e-10 for k, v in out["G0"].items() if k.startswith("h/t")))

# ---------- G1 ----------
spec = importlib.util.spec_from_file_location("flat_common", HERE.parent / "mixture-benchmark" / "common.py")
flat_common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flat_common)
flat = flat_common.Model(damped=False)
new = Model(0.0)
g1 = {
    "frequencies_rel": float(np.abs(new.frequencies[:5] / flat.frequencies - 1).max()),
    "symmetric_modes_are_1_3_5": [k + 1 for k in new.sym_index] == [1, 3, 5],
    "phi_diff": float(np.abs(new.phi - flat.phi).max() / np.abs(flat.phi).max()),
    "M_diff": float(np.abs(new.M - flat.M).max()),
    "K_diff_rel": float(np.abs(new.K - np.asarray(flat.system.K)).max() / np.abs(flat.system.K).max()),
}
forces, energies = [], []
for _ in range(5):
    u = random_state(new, 3 * THICK)
    forces.append(float(np.abs(new.internal_force(u) - flat.internal_force(u)).max() / np.abs(flat.internal_force(u)).max()))
    energies.append(float(abs(new.strain_energy(u)[0] / flat.strain_energy(u)[0] - 1)))
g1["internal_force_rel"] = max(forces)
g1["strain_energy_rel"] = max(energies)
# A start state of the flat benchmark (case A at E0) against the condensed solver at the same modal coordinates.
state = flat.start_state((0.9, 0.1, 0.0), (1, 1, 1), flat_common.E0)
u_new, _ = new.condensed(state["q"])
g1["start_state_u_rel"] = float(np.abs(u_new - state["u"]).max() / np.abs(state["u"]).max())
g1["pass"] = bool(g1["frequencies_rel"] < 1e-10 and g1["symmetric_modes_are_1_3_5"] and g1["phi_diff"] < 1e-8
                  and g1["M_diff"] < 1e-14 and g1["K_diff_rel"] < 1e-12 and g1["internal_force_rel"] < 1e-12
                  and g1["strain_energy_rel"] < 1e-10 and g1["start_state_u_rel"] < 1e-6)
out["G1"] = g1
for k, v in g1.items():
    print("G1", k, v)

STAGEP.mkdir(parents=True, exist_ok=True)
(STAGEP / "checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("G0 pass:", out["G0"]["pass"], " G1 pass:", g1["pass"])
