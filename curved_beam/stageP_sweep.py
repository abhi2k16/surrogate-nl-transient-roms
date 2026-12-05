"""Stage P rise sweep (plan Section 4 and Stage P definitions 1-5, 8). Static and modal analyses only.

For each h/t: first six frequencies with symmetry; barrier energy downward and upward along the S1-load path;
test level E_c; condensed even-force fraction at E_c for S1, S2, mixture A and mixture B; frequency rule; and the
midspan displacement of the case-A start state at E_c. Then the rise is chosen by the pre-fixed rule.
"""
import json
import time

import numpy as np

from curved import E0, STAGEP, THICK, Model

RISES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
CAP = 100 * E0
DIRECTIONS = {"S1": (1.0, 0.0, 0.0), "S2": (0.0, 1.0, 0.0), "A": (0.9, 0.1, 0.0), "B": (0.5, 0.5, 0.0)}


def barrier(m, direction, rel_step=0.02, max_steps=4000):
    """Follow the S1-load path by prescribing the S1 coordinate; stop at the first zero of the lowest tangent
    eigenvalue (refined by bisection) or when the strain energy exceeds CAP."""
    phi1 = m.phi[:, [0]]
    q_ref = np.sqrt(2 * E0 / m.lam[0])
    dq = direction * rel_step * q_ref
    path = [(0.0, 0.0, 0.0, float(m.lowest_eigen(np.zeros(m.system.n_dof))[0]))]  # q, load, energy, eig
    u_prev = u_prev2 = np.zeros(m.system.n_dof)
    q = 0.0
    for step in range(1, max_steps + 1):
        q_new = q + dq
        guess = u_prev + (u_prev - u_prev2) if step > 2 else phi1[:, 0] * q_new
        u, g = m.condensed([q_new], phi=phi1, u_guess=guess)
        energy = float(m.strain_energy(u)[0])
        eig, vec = m.lowest_eigen(u)
        if eig <= 0:
            lo, hi, u_lo = q, q_new, u_prev
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                u_mid, g_mid = m.condensed([mid], phi=phi1, u_guess=u_lo)
                if m.lowest_eigen(u_mid)[0] > 0:
                    lo, u_lo = mid, u_mid
                else:
                    hi = mid
            u_c, g_c = m.condensed([lo], phi=phi1, u_guess=u_lo)
            eig_c, vec_c = m.lowest_eigen(u_c)
            symmetry = m.is_symmetric_field(vec_c)
            loads = [p[1] for p in path] + [float(g_c[0])]
            return {"critical": True, "q": float(lo), "energy": float(m.strain_energy(u_c)[0]), "load": float(g_c[0]),
                    "type": "limit point (symmetric eigenvector)" if symmetry > 0 else "bifurcation (antisymmetric eigenvector)",
                    "eigenvector_symmetry": symmetry, "max_abs_load_on_path": float(max(abs(x) for x in loads)),
                    "midspan_displacement_over_t": float(u_c[m.mid] / THICK), "steps": step}
        path.append((q_new, float(g[0]), energy, float(eig)))
        if energy > CAP:
            return {"critical": False, "q": float(q_new), "energy_reached": energy, "steps": step,
                    "midspan_displacement_over_t": float(u[m.mid] / THICK)}
        u_prev2, u_prev, q = u_prev, u, q_new
    raise RuntimeError("barrier path: step limit reached")


def even_fraction(m, shares, level):
    s = np.asarray(shares)
    q = np.sqrt(2 * level * s / m.lam)
    res = {}
    try:
        _, g_p = m.condensed(q)
        _, g_m = m.condensed(-q)
    except RuntimeError as err:
        return {"fraction": None, "error": str(err)}
    nl_p, nl_m = g_p - m.lam * q, g_m + m.lam * q
    res["fraction"] = float(np.linalg.norm(nl_p + nl_m) / max(np.linalg.norm(nl_p - nl_m), 1e-300))
    res["nonlinear_over_linear"] = float(np.linalg.norm(nl_p) / np.linalg.norm(m.lam * q))
    return res


def frequency_rule(f):
    fails = []
    names = list(f)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = f[names[i]], f[names[j]]
            r = max(a, b) / min(a, b)
            for k in (1, 2, 3):
                if abs(r - k) / k < 0.05:
                    fails.append(f"{names[i]}-{names[j]} ratio {r:.3f} near {k}:1")
    return fails


WORKERS = 5


def run_rise(rise):
    t0 = time.perf_counter()
    m = Model(rise)
    labels = ["S" if s else "A" for s in m.symmetric[:6]]
    row = {"frequencies_hz_first6": [float(x) for x in m.frequencies[:6]], "symmetry_first6": labels,
           "retained_modes_1based": [k + 1 for k in m.sym_index], "first_antisymmetric_1based": m.anti_index[0] + 1}
    down, up = barrier(m, -1.0), barrier(m, +1.0)
    row["barrier_down"], row["barrier_up"] = down, up
    barriers = [b["energy"] for b in (down, up) if b["critical"]]
    lower = min(barriers) if barriers else None
    level = 0.3 * lower if lower is not None else E0
    row["lower_barrier_J"], row["test_level_J"], row["test_level_over_E0"] = lower, level, level / E0
    row["even_force"] = {k: even_fraction(m, s, level) for k, s in DIRECTIONS.items()}
    named = {"S1": m.frequencies[m.sym_index[0]], "S2": m.frequencies[m.sym_index[1]],
             "S3": m.frequencies[m.sym_index[2]], "A1": m.frequencies[m.anti_index[0]]}
    row["retained_and_A1_hz"] = {k: float(v) for k, v in named.items()}
    row["frequency_rule_failures"] = frequency_rule(named)
    try:
        st = m.start_state((0.9, 0.1, 0.0), (1, 1, 1), level)
        row["caseA_start_midspan_over_t"] = float(st["u"][m.mid] / THICK)
    except RuntimeError as err:
        row["caseA_start_midspan_over_t"] = None
        row["caseA_start_error"] = str(err)
    frac = row["even_force"]["S1"]["fraction"]
    row["criteria"] = {"even_S1_at_least_0.2": bool(frac is not None and frac >= 0.2),
                       "barrier_at_least_3_level": bool(lower is None or lower >= 3 * level - 1e-15),
                       "frequency_rule": not row["frequency_rule_failures"]}
    row["meets_all"] = all(row["criteria"].values())
    row["seconds"] = time.perf_counter() - t0
    line = (f"h/t={rise}: modes {''.join(labels)}  f={np.round(m.frequencies[:6], 1)}  "
            f"down={'%.3g mJ (%s)' % (down['energy'] * 1e3, down['type'][:5]) if down['critical'] else 'none'}  "
            f"up={'%.3g mJ' % (up['energy'] * 1e3) if up['critical'] else 'none'}  Ec={level * 1e3:.3g} mJ  "
            f"even S1/S2/A/B={[None if v['fraction'] is None else round(v['fraction'], 3) for v in row['even_force'].values()]}  "
            f"freq fails={row['frequency_rule_failures']}  meets={row['meets_all']}  ({row['seconds']:.0f} s)")
    return rise, row, line


def main():
    from multiprocessing import Pool
    results = {"rises_h_over_t": RISES, "cap_J": CAP, "E0_J": E0, "workers": WORKERS, "per_rise": {}}
    start = time.perf_counter()
    with Pool(WORKERS) as pool:
        for rise, row, line in pool.imap_unordered(run_rise, RISES):
            results["per_rise"][str(rise)] = row
            print(line, flush=True)
    results["per_rise"] = {str(r): results["per_rise"][str(r)] for r in RISES}
    chosen = [r for r in RISES if results["per_rise"][str(r)]["meets_all"]]
    results["chosen_h_over_t"] = chosen[0] if chosen else None
    results["rises_meeting_all"] = chosen
    results["seconds_total"] = time.perf_counter() - start
    STAGEP.mkdir(parents=True, exist_ok=True)
    (STAGEP / "sweep.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("rises meeting all criteria:", chosen, " chosen:", results["chosen_h_over_t"], flush=True)


if __name__ == "__main__":
    main()
