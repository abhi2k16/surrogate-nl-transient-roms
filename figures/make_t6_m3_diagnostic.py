"""POST-TEST look at why M3 fails on T6 (Figure S1). Read-only on results/: frozen fits and saved start states are loaded.
Usage: python -I make_t6_m3_diagnostic.py   (writes reports/latex/figures/t6_m3_diagnostic.pdf)"""
import numpy

_blas = numpy.eye(200)
_blas @ _blas

import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

BENCH = Path(r"C:\Users\abhij\Desktop\Physical_ML\Surrogated_ROM_papers\benchmarks\mixture-benchmark")
sys.path.insert(0, str(BENCH))
import common as C  # noqa: E402
import rom  # noqa: E402
import stage2  # noqa: E402

out = BENCH.parents[1] / "reports" / "latex" / "figures"
out.mkdir(parents=True, exist_ok=True)
full = rom.Full()
start = np.load(C.STAGE0 / "start_states.npz")
u0, v0 = start["u_40_T6"][full.free], start["v_40_T6"][full.free]
exact = -full.phi.T @ (full.C @ v0 + full.internal(u0))
lam = np.load(stage2.reference_path("T6", "fine", False))["lam"][stage2.MODE_COLUMNS]

names = [f"M3_{b}_{i}" for b in ("large", "small") for i in range(1, 6)]
rows, runs = {}, {}
for name in names:
    model = rom.load_model(stage2.FROZEN / f"{name}.npz")
    q0, w0 = model.initial(full, u0, v0)
    a0 = np.asarray(model.acceleration(q0, w0))[:3]
    rows[name] = a0
    r = len(q0)
    e0 = 0.5 * (w0[:3] @ w0[:3] + lam @ q0[:3] ** 2)

    def rhs(t, y, model=model, r=r):
        return np.concatenate([y[r:], model.acceleration(y[:r], y[r:])])

    def runaway(t, y, r=r, e0=e0):
        return 10 * e0 - 0.5 * (y[r:r + 3] @ y[r:r + 3] + lam @ y[:3] ** 2)

    runaway.terminal = True
    with np.errstate(all="ignore"):
        sol = solve_ivp(rhs, (0.0, 80e-3), np.r_[q0, w0], method="DOP853", rtol=1e-8, atol=1e-12, events=runaway)
    en = 0.5 * (sol.y[r:r + 3] ** 2).sum(axis=0) + 0.5 * (lam[:, None] * sol.y[:3] ** 2).sum(axis=0)
    runs[name] = (sol.t, en / e0, sol.t[-1], sol.status)
    print(name, "start acceleration", np.round(a0, 1).tolist(), "| crossing at", round(sol.t[-1] * 1e6, 1), "us, status", sol.status)
print("full model start acceleration", np.round(exact, 1).tolist())

# mode-5 ray: scale only the mode-5 coordinate of the T6 start state, other coordinates fixed
model = rom.load_model(stage2.FROZEN / "M3_large_1.npz")
q0, w0 = model.initial(full, u0, v0)
s = np.linspace(0, 1, 41)
ray = []
for k in s:
    q = q0.copy()
    q[2] = k * q0[2]
    ray.append(np.asarray(model.acceleration(q, w0))[:3])
ray = np.array(ray)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
x = np.arange(3)
w = 0.07
for j, name in enumerate(names):
    ax[0].bar(x + (j - 4.5) * w, rows[name], w, color="#c0392b" if "large" in name else "#e59866",
              label="Large budget" if j == 0 else "Small budget" if j == 5 else None)
ax[0].plot(x, exact, "k_", ms=22, mew=2, label="Full FE model")
ax[0].set_xticks(x, ["mode 1", "mode 3", "mode 5"])
ax[0].set_ylabel("modal acceleration (m kg$^{1/2}$ s$^{-2}$)")
ax[0].set_title("(a) start acceleration")
ax[0].legend(fontsize=7)
for j, label in enumerate(("mode 1", "mode 3", "mode 5")):
    ax[1].plot(s, ray[:, j], color=f"C{j}", label=f"M3 {label}")
    ax[1].plot([1.0], [exact[j]], "o", color=f"C{j}", mfc="white", ms=7, mew=1.6, clip_on=False,
               label="Full model, T6 start only" if j == 0 else None)
ax[1].set_xlabel("mode-5 coordinate / its T6 start value (others fixed)")
ax[1].set_ylabel("M3 modal acceleration (m kg$^{1/2}$ s$^{-2}$)")
ax[1].set_title("(b) M3_large_1: mode-5 scan")
ax[1].legend(fontsize=7)
for name, (t, e, tc, st) in runs.items():
    ax[2].semilogy(t * 1e6, np.maximum(e, 1e-3), color="#c0392b" if "large" in name else "#e59866", lw=1)
ax[2].axhline(10, color="k", ls="--", lw=1)
ax[2].set_xlabel("time (µs)")
ax[2].set_ylabel("modal energy / start energy")
ax[2].set_title("(c) energy until the limit (dashed)")
fig.tight_layout()
fig.savefig(out / "t6_m3_diagnostic.pdf")
print("written")
