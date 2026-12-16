#!/usr/bin/env python3
"""One exhaustive pass per delay over {max(1,d)..16}^6 (A = 15, C = 3), storing the GROUP sums
(sum of AoII, updates after the first one, last update slot), so that the exact optimum on any union of
groups (train, test, full, leave-one-dataset-out, sparse) and any A <= 15 is a filter.
The arrays go to AOII_CACHE (about 4 GB in total).  Usage: python enumerate_tables.py 2 3 4 0 sm"""
import json, sys, time
import numpy as np
import fasteval as F
import kernels as R
import sources as SRC

R.CACHE.mkdir(parents=True, exist_ok=True)


def run(name, pack, grp, G, d, labels):
    vals = np.arange(max(1, d), 17, dtype=np.int64); M = len(vals) ** 6
    fn = R.CACHE / f"{name}.npy"; meta = R.CACHE / f"{name}.json"
    if meta.exists():
        print(name, "already done", flush=True); return
    t0 = time.time()
    mm = np.lib.format.open_memmap(fn, mode="w+", dtype=np.int32, shape=(M, G, 3))
    step = 500_000
    for lo in range(0, M, step):
        F.ram_guard(min_gb=6.0)
        hi = min(M, lo + step)
        mm[lo:hi] = R.enum_groups(pack.g, pack.runend, pack.starts, pack.lens, grp, G, vals, 3, d, lo, hi)
        if (lo // step) % 5 == 0:
            print(name, hi, M, round(time.time() - t0), flush=True)
    mm.flush(); del mm
    T = [int(pack.lens[grp == j].sum()) for j in range(G)]; n = [int((grp == j).sum()) for j in range(G)]
    json.dump(dict(d=d, vals=vals.tolist(), C=3, groups=labels, slots=T, clips=n, seconds=round(time.time() - t0)),
              open(meta, "w", encoding="utf-8"), indent=1)
    print(name, "done", round(time.time() - t0), flush=True)


def main():
    vids, keys, train, test = R.setup()
    grp, uniq = R.groups(vids, keys, train)
    full = F.Pack(vids, keys)
    print("groups", uniq, flush=True)
    for a in sys.argv[1:]:
        if a == "sm":
            pk = SRC.small(SRC.semi_markov_pack(vids, train)[0])
            run("enum_semimarkov_d2", pk, np.zeros(len(pk.lens), np.int64), 1, 2, ["semi-Markov train model, 40 x 5000"])
        else:
            run(f"enum_corpus_d{a}", full, grp, len(uniq), int(a), uniq)


if __name__ == "__main__":
    main()
