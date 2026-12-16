#!/usr/bin/env python3
"""Wall-clock of the heuristic (14 multipliers, 4 starts, C = 3) and of the exhaustive enumeration, d = 2.
Both kernels are compiled first.  Enumeration is timed on 200 000 random A = 15 tables and scaled to 15^6."""
import json, time
import numpy as np
import fasteval as F, kernels as R, mixtures as L, design as DD
vids, keys, train, test = R.setup(); out = {}
rng = np.random.default_rng(F.SEED)
for nm, ks in (("train", train), ("full", keys)):
    p = F.Pack(vids, ks); DD.algorithm1(p, 7, 2); R.tabs_sums(p, rng.integers(2, 17, (1000, 6)), 2)
    for A in (7, 15):
        t = time.time(); tabs, _ = DD.algorithm1(p, A, 2); a1 = time.time() - t
        n = min(200000, A ** 6); q = rng.integers(2, A + 2, (n, 6)); t = time.time(); R.tabs_sums(p, q, 2); e = (time.time() - t) / n * A ** 6
        out[f"{nm}|{A}"] = dict(algorithm1_s=a1, enumeration_s=e, n_tables=A ** 6, tables_found=len(tabs)); print(nm, A, out[f"{nm}|{A}"], flush=True)
L.jdump("timing.json", out)
