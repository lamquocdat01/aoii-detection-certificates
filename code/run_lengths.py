#!/usr/bin/env python3
"""Measured runs of wrong display against the bounds: longest run for each number N of transitions, for every table of the
reported designs (bound of Corollary 3) and for periodic sampling (Corollary 2).  Full workload, d = 2.
Output: results/run_lengths.json"""
import json
import numpy as np
import fasteval as F
import kernels as R
import mixtures as L
import slotsim as ST

D = 2


def main():
    vids, keys, train, test = R.setup(); full = F.Pack(vids, keys); DE = json.load(open(F.RESULTS / "design.json", encoding="utf-8"))["designs"]; rows = []; todo = []
    for A, ab in L.CFG5:
        x = DE[f"d2|train|{A}|{ab}"]
        for t in dict.fromkeys((tuple(x["lo"]), tuple(x["hi"]))):
            todo.append(("history", A, ab, t))
        todo.append(("periodic", A, ab, (round(1 / ab),) * 6))
    for nm, A, ab, t in todo:
        a = L.run(full, t, A + 1, D)[0]; by = {}; cnt = {}
        for n, N in ST.runs_vs_N(full.g, a, full.starts, full.lens, D):
            by[int(N)] = max(by.get(int(N), 0), int(n)); cnt[int(N)] = cnt.get(int(N), 0) + 1
        K, kap, kmn = max(t), max(t[0], t[3]), min(t[0], t[3]); bd = {N: F.run_bound(K, kap, kmn, N, D) for N in by}
        rows.append(dict(policy=nm, A=A, abar=ab, table=t, K=K, kappa=kap, kappa_min=kmn, longest={str(N): by[N] for N in sorted(by)}, runs={str(N): cnt[N] for N in sorted(cnt)}, bound={str(N): bd[N] for N in sorted(bd)},
                         holds=all(by[N] <= bd[N] for N in by), attained=sum(by[N] == bd[N] for N in by), sup=int(a.max()), share_N1=cnt[1] / sum(cnt.values()), worst_ratio=max(by[N] / bd[N] for N in by)))
        print({k: v for k, v in rows[-1].items() if k != "runs"})
    L.jdump("run_lengths.json", dict(d=D, rows=rows))


main()
