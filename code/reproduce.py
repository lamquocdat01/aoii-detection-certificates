#!/usr/bin/env python3
"""Run the analysis in order and compare every value with expected/numbers.json, key by key.
Usage: python reproduce.py [--skip-enumeration] [--compare-only]
--skip-enumeration reads the enumeration arrays from AOII_CACHE (default <repo>/cache); their SHA-256 values are in
expected/enumeration_sha256.txt.
Wall-clock fields are not compared.  Exit code 0 only if every other value agrees."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["sources.py", "enumerate_tables.py 2 sm 3 4 0", "design.py design price test", "experiments.py", "splits.py", "smoothed.py", "class_size.py", "phases.py", "tail_bound.py",
          "worst_case.py", "offline_bound.py", "run_lengths.py", "boundary.py", "guard_tuned.py", "timing.py", "workload.py", "latency.py", "sanity_checks.py", "collect_numbers.py"]
CLOCK = {"runtime_s", "seconds", "total_seconds", "n_found"}


def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in CLOCK:
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", "missing")); continue
            diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, "length"))
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) or isinstance(b, float):
        same = a == b or (a is not None and b is not None and (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))))
        if not same:
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def count(a):
    if isinstance(a, dict):
        return sum(count(v) for k, v in a.items() if k not in CLOCK)
    return sum(map(count, a)) if isinstance(a, list) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-enumeration", action="store_true"); ap.add_argument("--compare-only", action="store_true"); o = ap.parse_args()
    if not o.compare_only:
        for s in STAGES:
            if o.skip_enumeration and s.startswith("enumerate"):
                continue
            t = time.time(); print("==", s, flush=True); subprocess.run([sys.executable, "-u", *[str(HERE / s.split()[0])], *s.split()[1:]], check=True, stdout=subprocess.DEVNULL); print("   %.0f s" % (time.time() - t), flush=True)
    import fasteval as F
    new = json.load(open(F.RESULTS / "numbers.json", encoding="utf-8")); ref = json.load(open(HERE.parent / "expected" / "numbers.json", encoding="utf-8")); d = diff(new, ref)
    for x in d[:40]:
        print("DIFF", x)
    print(f"{count(ref) - len(d)} of {count(ref)} values agree"); sys.exit(bool(d))
