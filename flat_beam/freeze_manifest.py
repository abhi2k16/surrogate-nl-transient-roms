"""Stage 1 freeze manifest: SHA-256 hashes of the code, settings, results and data fixed before Stage 2.

Added on 3 December 2026, after the study. The original results/stage1/freeze_manifest.json (30 November 2026, 00:16) was
written by a one-off command that was not saved; this script writes the same groups and files, and can check an existing
manifest. stage2.py requires the manifest before it writes the Stage 2 manifest.

Usage: python freeze_manifest.py verify   (read-only: rebuild the file list and compare with the existing manifest)
       python freeze_manifest.py write    (only when no manifest exists, e.g. in a fresh reproduction)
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
CODE = ("common.py", "rom.py", "stage0_states.py", "stage0_convergence.py", "stage0_gates.py", "stage1_settings.py",
        "stage1_data.py", "stage1_select.py", "stage1_checks.py")
RESULTS = ("results/stage1/selection.json", "results/stage1/checks.json", "results/stage1/frozen_scores.json",
           "results/stage0/start_states.npz", "results/stage0/gates.json")
DEVELOPMENT = tuple(f"results/stage0/runs/{c}_n40_k3_w{w}_damped_tol1e-05.npz"
                    for c, w in (("A", 400), ("A", 80), ("B", 400), ("B", 80), ("V", 80)))


def listing():
    def npz(folder):
        return sorted(p.relative_to(HERE).as_posix() for p in (HERE / folder).glob("*.npz"))
    return {"code": CODE, "settings": ("stage1_settings.json",), "results": RESULTS,
            "frozen_models": npz("results/stage1/frozen"), "static_data": npz("results/stage1/static"),
            "training_data": npz("results/stage1/data"), "development_references": DEVELOPMENT}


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
    OUT.write_text(json.dumps({"frozen": time.strftime("%Y-%m-%d %H:%M"), "repository_commit": commit, "files": build()}, indent=1),
                   encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        sys.exit(0 if verify() else 1)
    elif sys.argv[1:] == ["write"]:
        write()
    else:
        sys.exit(__doc__)
