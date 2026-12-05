"""Stage 1: static training data, setting selection on V, and the frozen models.

Usage: stage1_select.py static | select | freeze
Only the selection case V is simulated here.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common as C
import rom

STATIC = rom.STAGE1 / "static"
FROZEN = rom.STAGE1 / "frozen"
S = rom.SETTINGS
SEEDS = S["static_seeds"]
BUDGETS = ("small", "large")
WORKERS = 6
_full = None


def full():
    global _full
    if _full is None:
        _full = rom.Full()
    return _full


# ---------------------------------------------------------------- static data
def make_static():
    STATIC.mkdir(parents=True, exist_ok=True)
    f = full()
    ranges = rom.static_ranges()
    begun = time.perf_counter()
    limits, limit_solves = rom.load_limits(f, ranges)
    np.savez(STATIC / "ranges.npz", ranges=ranges, load_limits=limits)
    cost = {"load_limit_solves": limit_solves, "load_limit_seconds": time.perf_counter() - begun, "M1": {}, "M2_basis": {}, "M2": {}}
    for budget in BUDGETS:
        for seed in SEEDS:
            begun = time.perf_counter()
            d = rom.m1_data(f, S["M1"]["budgets"][budget], seed, limits)
            seconds = time.perf_counter() - begun
            np.savez_compressed(STATIC / f"m1_{budget}_{seed}.npz", **d)
            cost["M1"][f"{budget}_{seed}"] = {"static_solves": d["static_solves"], "seconds": seconds,
                                              "q_over_range": (np.abs(d["q"]).max(0) / ranges).tolist()}
            print("M1", budget, seed, f"{seconds:.0f} s", flush=True)
    for nd in S["M2"]["dual_modes"]:
        begun = time.perf_counter()
        basis, solves, info = rom.m2_basis(f, nd)
        r2 = rom.m2_ranges(f, basis, ranges)
        cost["M2_basis"][str(nd)] = {"static_solves": solves, "seconds": time.perf_counter() - begun}
        np.savez_compressed(STATIC / f"m2_basis_{nd}.npz", basis=basis, ranges=r2)
        for budget in BUDGETS:
            for seed in SEEDS:
                begun = time.perf_counter()
                d = rom.m2_data(f, basis, r2, budget, seed)
                seconds = time.perf_counter() - begun
                np.savez_compressed(STATIC / f"m2_{nd}_{budget}_{seed}.npz", **d)
                cost["M2"][f"{nd}_{budget}_{seed}"] = {"force_evaluations": d["force_evaluations"], "seconds": seconds}
        print("M2", nd, "duals done", flush=True)
    (STATIC / "cost.json").write_text(json.dumps(cost, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- candidates
def candidates():
    out = []
    for budget in BUDGETS:
        out += [("M1", budget, {"ridge": r}) for r in S["M1"]["ridge"]]
        out += [("M2", budget, {"dual_modes": n, "ridge": r}) for n in S["M2"]["dual_modes"] for r in S["M2"]["ridge"]]
        out += [("M3", budget, {"degree": d, "skip_s": k, "ridge": r}) for d in S["M3"]["degree"] for k in S["M3"]["skip_s"] for r in S["M3"]["ridge"]]
        out += [("M4", budget, {"skip_s": k, "ridge": r}) for k in S["M4"]["skip_s"] for r in S["M4"]["ridge"]]
    return out


def build(method, budget, setting, replicate):
    f = full()
    if method == "M0":
        return rom.build_m0(f)
    if method == "M1":
        ranges = np.load(STATIC / "ranges.npz")["ranges"]
        data = dict(np.load(STATIC / f"m1_{budget}_{replicate}.npz"))
        return rom.build_m1(f, data, ranges, setting["ridge"])
    if method == "M2":
        b = np.load(STATIC / f"m2_basis_{setting['dual_modes']}.npz")
        data = dict(np.load(STATIC / f"m2_{setting['dual_modes']}_{budget}_{replicate}.npz"))
        return rom.build_m2(f, b["basis"], data, b["ranges"], setting["ridge"])
    if method == "M3":
        return rom.build_m3(f, str(replicate), budget, setting["degree"], setting["skip_s"], setting["ridge"])
    return rom.build_m4(f, str(replicate), budget, setting["skip_s"], setting["ridge"])


def score(item):
    method, budget, setting, replicate = item
    begun = time.perf_counter()
    model = build(method, budget, setting, replicate)
    fit_seconds = time.perf_counter() - begun
    result = rom.selection_score(full(), model)
    result.update(method=method, budget=budget, setting=setting, replicate=replicate, build_seconds=fit_seconds)
    return result


def select():
    items = [(m, b, s, r) for m, b, s in candidates() for r in SEEDS]
    items.sort(key=lambda i: {"M2": 0, "M3": 1, "M1": 2, "M4": 3}[i[0]])
    results, begun = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(score, i) for i in items]
        for count, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if count % 50 == 0 or count == len(items):
                print(f"{count}/{len(items)} scored (elapsed {time.perf_counter() - begun:.0f} s)", flush=True)
    results.sort(key=lambda r: (r["method"], r["budget"], json.dumps(r["setting"], sort_keys=True), r["replicate"]))
    chosen = {}
    for method in ("M1", "M2", "M3", "M4"):
        for budget in BUDGETS:
            table = []
            for _, _, setting in [c for c in candidates() if c[0] == method and c[1] == budget]:
                rows = [r for r in results if r["method"] == method and r["budget"] == budget and r["setting"] == setting]
                assert len(rows) == len(SEEDS)
                scores = [r["score"] for r in rows]
                table.append({"setting": setting, "median": float(np.median(scores)), "min": min(scores), "max": max(scores),
                              "failed": sum(r["status"] != "ok" for r in rows), "coefficients": rows[0]["coefficients"]})
            best = min(t["median"] for t in table)
            close = [t for t in table if t["median"] <= best * (1 + S["selection"]["tie_fraction"])]
            pick = min(close, key=lambda t: (t["coefficients"], t["median"]))
            chosen[f"{method}_{budget}"] = {**pick, "best_median": best, "candidates": len(table), "within_tie": len(close), "table": table}
            print(method, budget, pick["setting"], f"median {pick['median']:.5g} (best {best:.5g}), range {pick['min']:.4g}-{pick['max']:.4g}, failed {pick['failed']}")
    (rom.STAGE1 / "selection.json").write_text(json.dumps({"runs": results, "chosen": chosen}, indent=1), encoding="utf-8")


def freeze():
    FROZEN.mkdir(parents=True)  # refuses to overwrite an existing freeze
    f = full()
    chosen = json.loads((rom.STAGE1 / "selection.json").read_text(encoding="utf-8"))["chosen"]
    scores = {}
    entries = [("M0", "none", {}, 0)] + [(m, b, chosen[f"{m}_{b}"]["setting"], r) for m in ("M1", "M2", "M3", "M4") for b in BUDGETS for r in SEEDS]
    for method, budget, setting, replicate in entries:
        model = build(method, budget, setting, replicate)
        name = f"{method}_{budget}_{replicate}"
        rom.save_model(f, model, FROZEN / f"{name}.npz")
        reloaded = rom.load_model(FROZEN / f"{name}.npz")
        a, b = rom.selection_score(f, model), rom.selection_score(f, reloaded)
        assert a["status"] == b["status"] and (a["status"] != "ok" or np.allclose(a["common"], b["common"], rtol=1e-6, atol=1e-9)), (name, a, b)
        scores[name] = {**b, "setting": setting}
        print(name, b["status"], f"{b['score']:.5g}", flush=True)
    (rom.STAGE1 / "frozen_scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"static": make_static, "select": select, "freeze": freeze}[sys.argv[1]]()
