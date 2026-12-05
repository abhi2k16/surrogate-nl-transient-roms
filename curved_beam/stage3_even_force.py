"""Even/odd split of the condensed nonlinear modal force along the C1 reference response (read-only, optional).

At states q(t) sampled from the C1 1.953 us reference (S1-S3 coordinates), the condensed modal load g(q) is solved
at +q and -q, as in Stage P (stageP_sweep.even_fraction). With the linear part removed, nl(q) = g(q) - lam q:
    even part = (nl(q) + nl(-q)) / 2,   odd part = (nl(q) - nl(-q)) / 2.
Both parts are reported with the linear force |lam q| and the linear modal energy of q, because their ratio alone
grows as the amplitude decays (even part ~ amplitude^2, odd part ~ amplitude^3).
Outputs: results/stage3/even_force_C1.json and even_force_C1.pdf/.png
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import curved as C

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage3"
OUT.mkdir(parents=True, exist_ok=True)
EVERY = 0.0002  # s

model = C.benchmark_model(40)
with np.load(HERE / "results" / "stage2" / "reference" / "C1_k3.npz") as ref:
    t_all, q_all, sym = ref["t"], ref["q_all"], ref["sym_index"][:3]
pick = np.unique(np.round(np.arange(0, C.WINDOW + 1e-12, EVERY) / (t_all[1] - t_all[0])).astype(int))
pick = pick[pick < len(t_all)]
t, q = t_all[pick], q_all[pick][:, sym]
lam = model.lam

rows, start = [], time.time()
u_p = u_m = None
for k, qk in enumerate(q):
    try:
        u_p, g_p = model.condensed(qk, u_guess=u_p)
        u_m, g_m = model.condensed(-qk, u_guess=u_m)
    except RuntimeError:  # restart from the stress-free shape if continuation fails
        u_p, g_p = model.condensed(qk)
        u_m, g_m = model.condensed(-qk)
    nl_p, nl_m = g_p - lam * qk, g_m + lam * qk
    even, odd = (nl_p + nl_m) / 2, (nl_p - nl_m) / 2
    rows.append({"t": float(t[k]), "q": qk.tolist(), "even": even.tolist(), "odd": odd.tolist(),
                 "linear_norm": float(np.linalg.norm(lam * qk)),
                 "linear_modal_energy_over_Ec": float(0.5 * np.sum(lam * qk**2) / C.E_C)})
print(f"{len(rows)} states in {time.time() - start:.0f} s")

even_n = np.array([np.linalg.norm(r["even"]) for r in rows])
odd_n = np.array([np.linalg.norm(r["odd"]) for r in rows])
lin_n = np.array([r["linear_norm"] for r in rows])
energy = np.array([r["linear_modal_energy_over_Ec"] for r in rows])
ratio = even_n / odd_n
amp = np.sqrt(energy)  # amplitude relative to the E_c amplitude

# Fits on log scales: even ~ amp^a, odd ~ amp^b (states above 5% of the E_c amplitude)
ok = amp > 0.05
slope_even = float(np.polyfit(np.log(amp[ok]), np.log(even_n[ok]), 1)[0])
slope_odd = float(np.polyfit(np.log(amp[ok]), np.log(odd_n[ok]), 1)[0])
summary = {
    "samples": len(rows), "every_s": EVERY,
    "ratio_even_over_odd": {"min": float(ratio.min()), "median": float(np.median(ratio)), "max": float(ratio.max()),
                            "first_10ms_median": float(np.median(ratio[t <= 0.01])),
                            "last_10ms_median": float(np.median(ratio[t >= C.WINDOW - 0.01]))},
    "even_over_linear": {"max": float((even_n / lin_n).max()), "median": float(np.median(even_n / lin_n))},
    "odd_over_linear": {"max": float((odd_n / lin_n).max()), "median": float(np.median(odd_n / lin_n))},
    "amplitude_over_Ec_amplitude": {"min": float(amp.min()), "max": float(amp.max())},
    "power_law_slopes_vs_amplitude": {"even": slope_even, "odd": slope_odd},
    "fraction_of_samples_even_exceeds_odd": float(np.mean(ratio > 1)),
}
(OUT / "even_force_C1.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))

INK, GRID = "#222222", "#d9d9d9"
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
a.plot(t * 1e3, lin_n, color=INK, lw=1, label="Linear force")
a.plot(t * 1e3, even_n, color=COLORS[0], lw=1.5, label="Even part")
a.plot(t * 1e3, odd_n, color=COLORS[1], lw=1.5, label="Odd part")
a.set_yscale("log"); a.set_xlabel("Time (ms)"); a.set_ylabel("Modal force norm")
a.set_title("(a) Force parts along C1", fontsize=8, loc="left")
b.loglog(amp, even_n, ".", ms=3, color=COLORS[0], label=f"Even (slope {slope_even:.2f})")
b.loglog(amp, odd_n, ".", ms=3, color=COLORS[1], label=f"Odd (slope {slope_odd:.2f})")
b.set_xlabel("Amplitude / amplitude at $E_c$"); b.set_ylabel("Modal force norm")
b.set_title("(b) Against amplitude", fontsize=8, loc="left")
c.semilogy(t * 1e3, ratio, color=COLORS[2], lw=1.5)
c.axhline(1, color=INK, lw=0.8, ls="--")
c.set_xlabel("Time (ms)"); c.set_ylabel("Even / odd")
c.set_title("(c) Ratio", fontsize=8, loc="left")
for ax in (a, b, c):
    ax.grid(True, color=GRID, lw=0.5)
for ax in (a, b):
    ax.legend(fontsize=7, frameon=False, loc="lower left")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"even_force_C1.{ext}", dpi=300)
