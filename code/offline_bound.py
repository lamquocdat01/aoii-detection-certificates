#!/usr/bin/env python3
"""Offline lower bound on every causal scheduler (same cap A+1, same budget, same d,
same warm start).  seed = 42.

For a multiplier lam >= 0, an offline scheduler that knows the whole trace minimises
    sum_t A_t + lam * sum_t s_t      subject to: s_0 = 1 in every clip, gaps <= A+1
by dynamic programming over (display value, pending updates, slots since last update,
current AoII run length r).  Every causal scheduler's realised schedule is feasible for
this problem, so for every causal pi with rate a(pi) <= abar:
    J(pi) >= J_off(lam) - lam * a(pi) >= J_off(lam) - lam * abar,
and LB(abar) = max_lam [J_off(lam) - lam*abar] is a valid lower bound (Lagrangian dual).
The AoII increment is counted as min(r, R): with R large enough it is exact, and in any
case it can only lower the bound.  R = 400 and R = 800 are compared.
Output: results/offline.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fasteval as F  # noqa: E402

D = 2
CONFIGS = ((7, 0.25), (15, 0.125), (15, 0.25), (15, 0.5))
INF = 1e30


@njit(cache=True)
def dp_clip(g, A, d, lam, R):
    """returns (min cost, number of updates, AoII sum) for one clip (offline optimum).
    d >= 1.  state index: ((disp * NM + mask) * (A+1) + j) * (R+1) + r"""
    T = g.shape[0]
    NM = 1 << d
    S = 2 * NM * (A + 1) * (R + 1)
    V = np.full(S, INF); V2 = np.full(S, INF)
    NU = np.zeros(S, np.int64); NU2 = np.zeros(S, np.int64)
    SA = np.zeros(S, np.float64); SA2 = np.zeros(S, np.float64)
    r0 = 1 if g[0] != 0 else 0          # display 0 until the first delivery
    idx = ((0 * NM + 1) * (A + 1) + 0) * (R + 1) + r0
    V[idx] = r0 + lam; NU[idx] = 1; SA[idx] = r0
    rmax = r0
    for t in range(0, T - 1):
        x1 = g[t + 1]
        nrmax = 0
        for disp in range(2):
            for mask in range(NM):
                deliver = (mask >> (d - 1)) & 1
                ndisp = disp
                if deliver == 1:
                    ndisp = g[t + 1 - d]
                for j in range(A + 1):
                    base = ((disp * NM + mask) * (A + 1) + j) * (R + 1)
                    for r in range(rmax + 1):
                        v = V[base + r]
                        if v >= INF:
                            continue
                        for s in range(2):
                            if s == 0 and j == A:
                                continue          # cap reached: must update
                            nmask = ((mask << 1) | s) & (NM - 1)
                            nj = 0 if s == 1 else j + 1
                            if ndisp != x1:
                                nr = r + 1
                                if nr > R:
                                    nr = R
                                inc = nr
                            else:
                                nr = 0
                                inc = 0
                            cost = v + inc + lam * s
                            k = ((ndisp * NM + nmask) * (A + 1) + nj) * (R + 1) + nr
                            if cost < V2[k]:
                                V2[k] = cost
                                NU2[k] = NU[base + r] + s
                                SA2[k] = SA[base + r] + inc
                                if nr > nrmax:
                                    nrmax = nr
        # swap and reset
        for disp in range(2):
            for mask in range(NM):
                for j in range(A + 1):
                    base = ((disp * NM + mask) * (A + 1) + j) * (R + 1)
                    for r in range(max(rmax, nrmax) + 1):
                        V[base + r] = V2[base + r]; NU[base + r] = NU2[base + r]; SA[base + r] = SA2[base + r]
                        V2[base + r] = INF
        rmax = nrmax
    best = 0
    for k in range(S):
        if V[k] < V[best]:
            best = k
    return V[best], NU[best], SA[best]


@njit(parallel=True, cache=True)
def dp_many(g, starts, lens, A, d, lam, R):
    n = starts.shape[0]
    cost = np.zeros(n); nu = np.zeros(n, np.int64); sa = np.zeros(n)
    for i in prange(n):
        c, u, s = dp_clip(g[starts[i]:starts[i] + lens[i]], A, d, lam, R)
        cost[i] = c; nu[i] = u; sa[i] = s
    return cost, nu, sa


def joff(pack, A, lam, R):
    c, u, s = dp_many(pack.g, pack.starts, pack.lens, A, D, lam, R)
    T = pack.T
    return c.sum() / T, u.sum() / T, s.sum() / T


def lower_bound(pack, A, abar, R):
    """max over lam of J_off(lam) - lam*abar (concave); grid + golden refinement."""
    grid = np.geomspace(1e-3, 3.0, 22)
    vals = []
    for lam in grid:
        F.ram_guard(min_gb=1.0)
        jo, a, Jsum = joff(pack, A, lam, R)
        vals.append((jo - lam * abar, lam, a, Jsum))
    i = int(np.argmax([v[0] for v in vals]))
    lo = grid[max(i - 1, 0)]; hi = grid[min(i + 1, len(grid) - 1)]
    phi = (np.sqrt(5) - 1) / 2
    f = lambda lam: joff(pack, A, lam, R)
    x1 = hi - phi * (hi - lo); x2 = lo + phi * (hi - lo)
    r1 = f(x1); r2 = f(x2)
    for _ in range(10):
        if r1[0] - x1 * abar > r2[0] - x2 * abar:
            hi, x2, r2 = x2, x1, r1
            x1 = hi - phi * (hi - lo); r1 = f(x1)
        else:
            lo, x1, r1 = x1, x2, r2
            x2 = lo + phi * (hi - lo); r2 = f(x2)
    cand = vals + [(r1[0] - x1 * abar, x1, r1[1], r1[2]), (r2[0] - x2 * abar, x2, r2[1], r2[2])]
    best = max(cand, key=lambda v: v[0])
    return dict(LB=best[0], lam=best[1], offline_rate_at_lam=best[2], offline_meanA_at_lam=best[3],
                grid=[dict(lam=v[1], dual=v[0], rate=v[2], meanA=v[3]) for v in vals])


def main():
    t0 = time.time()
    vids = F.load_corpus()
    keys = sorted(vids)
    train, test = F.split_train_test(keys)
    te = F.Pack(vids, test)
    full = F.Pack(vids, keys)
    main = {(r["A"], r["abar"]): r for r in json.load(open(F.RESULTS / "main.json", encoding="utf-8"))["rows"] if r["d"] == D}
    out = dict(seed=F.SEED, d=D, method="Lagrangian dual of the offline DP",
               budget="interval rate <= abar implies sum n_i <= abar sum T_i + number of clips", configs=[])
    for A, abar in CONFIGS:
        m = main[(A, abar)]
        # allow the larger of the budget and the realised held-out rate of the history schedule
        eff = max(abar, m["history"]["rate"]) + len(te.lens) / te.T
        row = dict(A=A, abar=abar, rate_allowed=eff, history=m["history"]["J"], oracle=m["oracle"]["J"], periodic=m["periodic"]["J"])
        for R in (400, 800):
            row[f"R{R}"] = lower_bound(te, A, eff, R)
            print(A, abar, "R", R, round(row[f"R{R}"]["LB"], 5), round(time.time() - t0), flush=True)
        row["history_over_bound"] = row["history"] / row["R800"]["LB"]
        out["configs"].append(row)
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(F.RESULTS / "offline.json", "w", encoding="utf-8"), indent=1, default=float)
    print("done", out["seconds"])


if __name__ == "__main__":
    main()
