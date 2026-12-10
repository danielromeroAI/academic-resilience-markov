"""Gate 3 check: compare this computer's run with the committed reference run.

    python compare_run.py

Passes when (1) the derived data, tables and number macros have identical checksums, and
(2) every number in outputs/results.json equals the reference within 1e-9.
PNG figures may differ by font rendering across systems; check them visually.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL = 1e-9
EXACT_PREFIXES = ("data/derived/", "outputs/tables/", "outputs/numbers/")


def read_manifest(p):
    out = {}
    for line in Path(p).read_text().splitlines():
        h, f = line.split("  ", 1)
        out[f] = h
    return out


def walk(a, b, path, bad):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            walk(a.get(k), b.get(k), f"{path}/{k}", bad)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            walk(u, v, f"{path}[{i}]", bad)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= TOL):
            bad.append(f"{path}: {a} vs {b}")
    elif a != b:
        bad.append(f"{path}: {a!r} vs {b!r}")


def main():
    ok = True
    ref = read_manifest(ROOT / "outputs" / "MANIFEST.reference.sha256")
    cur = read_manifest(ROOT / "outputs" / "MANIFEST.sha256")
    for f, h in ref.items():
        if f.startswith(EXACT_PREFIXES) and cur.get(f) != h:
            ok = False
            print(f"MISMATCH (checksum): {f}")
    bad = []
    walk(json.loads((ROOT / "outputs" / "results_reference.json").read_text()),
         json.loads((ROOT / "outputs" / "results.json").read_text()), "", bad)
    for b in bad[:50]:
        print(f"MISMATCH (value): {b}")
    ok = ok and not bad
    print("REPRODUCED: identical to the reference run" if ok else "NOT REPRODUCED: see mismatches above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
