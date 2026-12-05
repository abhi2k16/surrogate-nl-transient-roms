"""Stage 1: static training data (M1), setting selection on V, and the frozen models (M0, M1, M3).

Usage: stage1_select.py static | select | freeze
Ported from the flat benchmark's stage1_select.py without M2 and M4. Only the selection case V is simulated here.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import rom_curved as rom

STATIC = rom.STAGE1 / "static"
FROZEN = rom.STAGE1 / "frozen"
S = rom.SETTINGS
SEEDS = S["static_seeds"]
BUDGETS = ("small", "large")
WORKERS = 5
_full = None


def full():
    global _full
    if _full is None:
        _full = rom.Full()
    return _full


def _ranges():
    r = np.load(STATIC / "ranges.npz")
    return (r["neg"], r["pos"])


# ---------------------------------------------------------------- static data
def static_job(item):
    budget, seed, limits = item
    f = full()
    begun = time.perf_counter()
    d = rom.m1_data(f, S["M1"]["budgets"][budget], seed, limits)
    seconds = time.perf_counter() - begun
    np.savez_compressed(STATIC / f"m1_{budget}_{seed}.npz", **d)
    return budget, seed, d["static_solves"], seconds, d["q"].min(0).tolist(), d["q"].max(0).tolist()


def make_static():
    STATIC.mkdir(parents=True, exist_ok=True)
    f = full()
    neg, pos = rom.static_ranges()
    begun = time.perf_counter()
    (lim_neg, lim_pos), limit_solves = rom.load_limits(f, (neg, pos))
    np.savez(STATIC / "ranges.npz", neg=neg, pos=pos, load_limit_neg=lim_neg, load_limit_pos=lim_pos)
    cost = {"ranges_neg": neg.tolist(), "ranges_pos": pos.tolist(), "load_limits_neg": lim_neg.tolist(),
            "load_limits_pos": lim_pos.tolist(), "load_limit_solves": limit_solves,
            "load_limit_seconds": time.perf_counter() - begun, "M1": {}}
    print("ranges -", np.round(neg, 8), "+", np.round(pos, 8), " load limits -", np.round(lim_neg, 2), "+", np.round(lim_pos, 2), flush=True)
    items = [(b, s, (lim_neg, lim_pos)) for b in BUDGETS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for future in as_completed([pool.submit(static_job, i) for i in items]):
            budget, seed, solves, seconds, qmin, qmax = future.result()
            cost["M1"][f"{budget}_{seed}"] = {"static_solves": solves, "seconds": seconds, "q_min": qmin, "q_max": qmax,
                                              "q_min_over_neg_range": (np.asarray(qmin) / -neg).tolist(),
                                              "q_max_over_pos_range": (np.asarray(qmax) / pos).tolist()}
            print("M1", budget, seed, f"{solves} solves, {seconds:.0f} s", flush=True)
    (STATIC / "cost.json").write_text(json.dumps(cost, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- candidates
def candidates():
    out = []
    for budget in BUDGETS:
        out += [("M1", budget, {"ridge": r}) for r in S["M1"]["ridge"]]
        out += [("M3", budget, {"degree": d, "skip_s": k, "ridge": r})
                for d in S["M3"]["degree"] for k in S["M3"]["skip_s"] for r in S["M3"]["ridge"]]
    return out


def build(method, budget, setting, replicate):
    f = full()
    if method == "M0":
        return rom.build_m0(f)
    if method == "M1":
        data = dict(np.load(STATIC / f"m1_{budget}_{replicate}.npz"))
        return rom.build_m1(f, data, _ranges(), setting["ridge"])
    return rom.build_m3(f, str(replicate), budget, setting["degree"], setting["skip_s"], setting["ridge"])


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
    results, begun = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(score, i) for i in items]
        for count, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if count % 50 == 0 or count == len(items):
                print(f"{count}/{len(items)} scored (elapsed {time.perf_counter() - begun:.0f} s)", flush=True)
    results.sort(key=lambda r: (r["method"], r["budget"], json.dumps(r["setting"], sort_keys=True), r["replicate"]))
    chosen = {}
    for method in ("M1", "M3"):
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
            print(method, budget, pick["setting"], f"median {pick['median']:.5g} (best {best:.5g}), "
                  f"range {pick['min']:.4g}-{pick['max']:.4g}, failed {pick['failed']}", flush=True)
    (rom.STAGE1 / "selection.json").write_text(json.dumps({"runs": results, "chosen": chosen}, indent=1), encoding="utf-8")


def freeze():
    FROZEN.mkdir(parents=True)  # refuses to overwrite an existing freeze
    f = full()
    chosen = json.loads((rom.STAGE1 / "selection.json").read_text(encoding="utf-8"))["chosen"]
    scores = {}
    entries = [("M0", "none", {}, 0)] + [(m, b, chosen[f"{m}_{b}"]["setting"], r) for m in ("M1", "M3") for b in BUDGETS for r in SEEDS]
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
