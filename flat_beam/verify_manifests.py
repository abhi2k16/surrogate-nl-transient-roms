"""Read-only check that the frozen files of the mixture benchmark are unchanged. Usage (any folder): python -I verify_manifests.py"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent.parent / "reports"
DOCUMENTS = {"plan": REPORTS / "Structural ROM benchmark plan.md", "amendment_3": REPORTS / "Structural ROM benchmark Amendment 3.md"}
BASES = (HERE, HERE / "results" / "stage2", HERE / "results" / "stage2" / "reduced")
failed = 0
for name in ("results/stage2/manifest.json", "results/stage2/correction/manifest.json"):
    manifest = json.loads((HERE / name).read_text(encoding="utf-8"))
    for key in ("files", "official_run_files"):
        listed = manifest.get(key, {})
        bad = []
        for entry, digest in listed.items():
            path = DOCUMENTS.get(entry) or next((b / entry for b in BASES if (b / entry).is_file()), None)
            if path is None or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                bad.append(entry)
        if listed:
            print(f"{name} [{key}]: {len(listed) - len(bad)} of {len(listed)} match", "" if not bad else f"| differ or missing: {bad[:10]}")
        failed += len(bad)
print("ALL MATCH" if not failed else f"{failed} FILES DIFFER OR ARE MISSING")
