"""Stage 1 freeze manifest of the curved-beam benchmark: SHA-256 hashes of the code, settings, results and data fixed
before Stage 2 (the held-out releases C1-C5).

Usage: python freeze_manifest.py write    (once, before Stage 2)
       python freeze_manifest.py verify   (read-only: rebuild the hashes and compare with the manifest)
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage1" / "freeze_manifest.json"
SUITE = HERE.parents[2] / "computation-suite"
CODE = ("curved.py", "rom_curved.py", "stageP_checks.py", "stageP_sweep.py", "stageP_timing.py", "stageP_figure.py",
        "stage0.py", "stage1_settings.py", "stage1_data.py", "stage1_select.py", "stage1_checks.py", "_boot/sitecustomize.py")
RESULTS = ("results/stageP/checks.json", "results/stageP/sweep.json", "results/stageP/timing.json",
           "results/stage0/states.json", "results/stage0/gates.json", "results/stage0/finer_step_check.json",
           "results/stage0/start_states.npz", "results/stage1/selection.json", "results/stage1/checks.json",
           "results/stage1/frozen_scores.json", "results/stage0/runs/V_n40_k3_w80_damped_tol1e-05.npz")


def listing():
    def files(folder, pattern):
        return sorted(p.relative_to(HERE).as_posix() for p in (HERE / folder).glob(pattern))
    return {"code": CODE, "settings": ("stage1_settings.json",), "results": RESULTS,
            "frozen_models": files("results/stage1/frozen", "*.npz"),
            "static_data": files("results/stage1/static", "*.npz") + files("results/stage1/static", "*.json"),
            "training_data": files("results/stage1/data", "*.npz")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    return {group: {name: sha(HERE / name) for name in names} for group, names in listing().items()}


def verify():
    existing = json.loads(OUT.read_text(encoding="utf-8"))["files"]
    files = build()
    same_names = {g: set(v) for g, v in files.items()} == {g: set(v) for g, v in existing.items()}
    bad = [f"{g}: {n}" for g, v in existing.items() for n, d in v.items() if files.get(g, {}).get(n) != d]
    total = sum(len(v) for v in existing.values())
    print(f"file list identical to the manifest: {same_names}; {total - len(bad)} of {total} hashes match")
    for b in bad:
        print("  differs:", b)
    return same_names and not bad


def write():
    assert not OUT.exists(), "the freeze manifest is written once"
    commit = subprocess.run(["git", "-C", str(SUITE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    files = build()
    OUT.write_text(json.dumps({"frozen": time.strftime("%Y-%m-%d %H:%M"), "fea_engine_repository_commit": commit,
                               "files": files}, indent=1), encoding="utf-8")
    print("written", OUT, {g: len(v) for g, v in files.items()})


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        sys.exit(0 if verify() else 1)
    elif sys.argv[1:] == ["write"]:
        write()
    else:
        sys.exit(__doc__)
