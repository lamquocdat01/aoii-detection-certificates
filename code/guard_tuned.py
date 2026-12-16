#!/usr/bin/env python3
"""Exploratory variant of the budget guard: the base table is optimised for the guarded loop itself, on the design
clips only.  It was added after the results of the simple guard were known and is reported as exploratory.
Candidates: the 1000 best tables of the enumeration for each of 24 multipliers, then pairwise local search per bucket
size.  The budget holds by Theorem 3, so mean AoII is the only criterion.  seed = 42.
Output: results/guard_tuned.json"""
import json
import numpy as np
from itertools import combinations, product
from numba import njit, prange
import fasteval as F
import kernels as R
import mixtures as L
import design as DD

CF = ((7, 0.25), (15, 0.125), (15, 0.25), (15, 0.5))


@njit(parallel=True, cache=True)
def sweep(g, runend, starts, lens, tabs, K, p, m, Bm, d):
    out = np.zeros(len(tabs), np.int64)
    for j in prange(len(tabs)):
        s = 0
        for i in range(len(starts)):
            a, n = starts[i], lens[i]
            s += R.replay(g, runend, a, n, R.sched_guard(g[a:a + n], tabs[j], 3, K, p, m, Bm, 0), d)
        out[j] = s
    return out


def optimise(pack, E, sel, A, ab, d):
    o, T, n = E.sums(sel); ok = np.flatnonzero(E.mx <= A + 1); c = R.slack(o[ok, 1], o[ok, 2], T, n, ab); short = set()
    for lam in np.geomspace(0.02, 50, 24):
        short.update(ok[np.argpartition(o[ok, 0] + lam * c, 1000)[:1000]].tolist())
    tabs = np.array([E.tab(i) for i in sorted(short)], np.int64); p, m = R.frac(ab); vals = np.arange(max(1, d), A + 2); best = None; grid = []
    for B in L.BGRID:
        f = lambda t: sweep(pack.g, pack.runend, pack.starts, pack.lens, t, A + 1, p, m, int(B * m), d)
        s = f(tabs); i = int(np.argmin(s)); cur, v = tabs[i], int(s[i])
        while True:
            N = []
            for pos in combinations(range(6), 2):
                q = np.array(list(product(vals, repeat=2))); t = np.tile(cur, (len(q), 1)); t[:, pos] = q; N.append(t)
            N = np.unique(np.concatenate(N), axis=0); s = f(N); i = int(np.argmin(s))
            if s[i] >= v:
                break
            cur, v = N[i], int(s[i])
        grid.append(dict(B=B, table=[int(x) for x in cur], J=v / pack.T))
        if best is None or grid[-1]["J"] < best["J"] - 1e-12:
            best = grid[-1]
    return dict(**best, A=A, abar=ab, d=d, grid=grid, n_shortlist=len(tabs))


def main():
    vids, keys, train, test = R.setup(); E = L.Enum(2); D = json.load(open(F.RESULTS / "design.json", encoding="utf-8"))
    out = dict(seed=F.SEED, status="exploratory; chosen on the design clips only", rows=[])
    jobs = [("train", "test")] + [("train_nonsparse", "sparse")] + [(f"not_{x}", f"only_{x}") for x in F.DATASETS]
    for trn, ev in jobs:
        pt = F.Pack(vids, DD.keyset(vids, keys, train, trn)); pe = F.Pack(vids, DD.keyset(vids, keys, train, ev)); W = L.boot_W(len(pe.lens))
        for A, ab in CF:
            g = optimise(pt, E, DD.IS[trn], A, ab, 2); o = L.guard_pc(pe, g); K = round(1 / ab); per = R.pc(pe, (K, K), 2).astype(float)
            h = L.mix_pc(pe, D["designs"][f"d2|{trn}|{A}|{ab}"]); g0 = D["guards"][f"d2|{trn}|{A}|{ab}"]; o0 = L.guard_pc(pe, g0)
            r = dict(design=trn, evaluation=ev, A=A, abar=ab, guard=g, train_J_simple_guard=g0["J"], J=L.J(o, pe), rate=L.rate(o), max_clip_rate=float((o[1] / np.maximum(o[2], 1)).max()),
                     J_simple_guard=L.J(o0, pe), J_unguarded=L.J(h, pe), J_periodic=L.J(per, pe), vs_periodic=L.compare(o, per, pe, W), vs_unguarded=L.compare(o, h, pe, W),
                     equal_rate=L.vs_family(o, L.per_family(pe, A, 2), pe, W))
            out["rows"].append(r)
            print(ev, A, ab, g["table"], "B", g["B"], "train %.4f (simple %.4f) | J %.4f a %.4f | simple %.4f unguarded %.4f periodic %.4f | gain %.3f %s eq %.3f %s" % (g["J"], g0["J"], r["J"], r["rate"], r["J_simple_guard"], r["J_unguarded"], r["J_periodic"],
                  r["vs_periodic"]["gain"], np.round(r["vs_periodic"]["gain_ci95"], 3), r["equal_rate"]["gain"] if r["equal_rate"]["gain"] is not None else np.nan, np.round(r["equal_rate"]["gain_ci95"], 3)), flush=True)
            L.jdump("guard_tuned.json", out)


if __name__ == "__main__":
    main()
