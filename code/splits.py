#!/usr/bin/env python3
"""Sensitivity of the held-out results to the split of the clips.  d = 2, A = 15, seed = 42.
The clips are dealt into 10 parts, stratified by dataset.  Every choice of 6 parts is a design set (210 splits, about
60/40 as the main split); schedules are designed on it by the same rules as in design.py and evaluated on the other 4
parts.  The splits overlap, so the spread over them is descriptive and not a confidence interval.
Needs enum_parts_d2.npy in AOII_CACHE (written on the first run, 1.4 GB).  Output: results/splits.json"""
from itertools import combinations

import numpy as np
from numba import njit, prange

import enumerate_tables as EN
import fasteval as F
import kernels as R
import mixtures as L
import sources as SRC

NP, ND, D, A = 10, 6, 2, 15
BUDGETS = (0.125, 0.25)


def parts(keys):
    rng = np.random.default_rng(F.SEED); p = np.empty(len(keys), np.int64); n = 0
    for ds in F.DATASETS:
        for i in rng.permutation([i for i, k in enumerate(keys) if k[0] == ds]):
            p[i] = n % NP; n += 1
    return p


@njit(parallel=True, cache=True)
def group_sum(mm, sel):
    M = mm.shape[0]; o = np.zeros((M, 3), np.int64)
    for i in prange(M):
        for j in sel:
            for k in range(3):
                o[i, k] += mm[i, j, k]
    return o


@njit(parallel=True, cache=True)
def argmin(o, lam, ab, only_c):
    """lowest index of the minimum of S + lam * c (or of c, ties by S), c = N - ab * U"""
    M = o.shape[0]; B = 64; v = np.full(B, np.inf); w = np.full(B, np.inf); ix = np.zeros(B, np.int64)
    for b in prange(B):
        for i in range(b * M // B, (b + 1) * M // B):
            c = o[i, 1] - ab * o[i, 2]
            x = c if only_c else o[i, 0] + lam * c
            y = o[i, 0] if only_c else 0.0
            if x < v[b] or (x == v[b] and y < w[b]):
                v[b] = x; w[b] = y; ix[b] = i
    k = 0
    for b in range(1, B):
        if v[b] < v[k] or (v[b] == v[k] and w[b] < w[k]):
            k = b
    return ix[k]


def design(o, ab):
    """exact optimum over two-schedule mixtures: cutting planes on the dual -> (value, i_lo, i_hi, theta)"""
    val = lambda i: (float(o[i, 0]), float(o[i, 1] - ab * o[i, 2]))
    hi = argmin(o, 0.0, ab, False); Sh, ch = val(hi)
    if ch <= 1e-9:
        return Sh, hi, hi, 0.0
    lo = argmin(o, 0.0, ab, True); Sl, cl = val(lo)
    while True:
        lam = (Sl - Sh) / (ch - cl); i = argmin(o, lam, ab, False); S, c = val(i)
        if S + lam * c >= Sl + lam * cl - 1e-7:
            break
        if c <= 1e-9:
            lo, Sl, cl = i, S, c
        else:
            hi, Sh, ch = i, S, c
    if abs(cl) <= 1e-9:
        return Sl, lo, lo, 0.0
    th = -cl / (ch - cl)
    return (1 - th) * Sl + th * Sh, lo, hi, th


def main():
    vids, keys, train, test = R.setup(); p = parts(keys); full = F.Pack(vids, keys)
    EN.run("enum_parts_d2", full, p, NP, D, [int(x) for x in range(NP)])
    mm = np.array(np.load(R.CACHE / "enum_parts_d2.npy", mmap_mode="r")); vals = np.arange(2, 17); ix = lambda t: int(sum((v - 2) * 15 ** (5 - k) for k, v in enumerate(t)))
    per = [ix((K,) * 6) for K in range(2, 17)]; pairs = [(a, b) for a in range(2, 17) for b in range(2, 17)]; pix = [ix((a,) * 3 + (b,) * 3) for a, b in pairs]
    T = np.array([full.lens[p == j].sum() for j in range(NP)])
    # check against design.py on the full corpus
    E = L.Enum(2); chk = [abs(design(group_sum(mm, np.arange(NP)), ab)[0] - E.design(lambda l: True, A, ab)["J"] * full.T) for ab in BUDGETS]; assert max(chk) < 1e-6, chk; del E
    rows = []
    for s in combinations(range(NP), ND):
        h = [j for j in range(NP) if j not in s]; o = group_sum(mm, np.array(s)); q = mm[:, h, :]; Th = T[h].sum()
        de = [k for k, j in zip(keys, p) if j in s]; he = [k for k, j in zip(keys, p) if j not in s]; pd_, ph = F.Pack(vids, de), F.Pack(vids, he)
        mk, _ = SRC.markov_pack(vids, de); om = R.tabs_sums(mk, pairs, 2); od = o[pix]; r = dict(design_parts=list(s), clips=len(de))
        ev = lambda i: q[i].sum(0).astype(float)
        fam = np.array([ev(i) for i in per])
        for ab in BUDGETS:
            v, lo, hi, th = design(o, ab); x = (1 - th) * ev(lo) + th * ev(hi); K = round(1 / ab); pe = ev(per[K - 2])
            m = R.best_mix(om[:, 0], R.slack(od[:, 1], od[:, 2], 0, 0, ab)); y = (1 - m[3]) * ev(pix[m[1]]) + m[3] * ev(pix[m[2]])
            tb = lambda i: tuple(int(vals[(i // 15 ** (5 - k)) % 15]) for k in range(6))
            ds = dict(lo=tb(lo), hi=tb(hi), theta=th, d=D); gd = L.guard_design(pd_, ds, A, ab, D); g = L.guard_pc(ph, gd).sum(1)
            eq = R.best_mix(fam[:, 0], fam[:, 1] - x[1] / x[2] * fam[:, 2]); ge = R.best_mix(fam[:, 0], fam[:, 1] - g[1] / g[2] * fam[:, 2])
            r[str(ab)] = dict(lo=ds["lo"], hi=ds["hi"], theta=float(th), design_J=float(v / T[list(s)].sum()), periodic=float(pe[0] / Th), history=float(x[0] / Th), rate=float(x[1] / x[2]), reduction=float(1 - x[0] / pe[0]),
                              equal_rate=float(1 - x[0] / eq[0]), markov=float(y[0] / Th), markov_rate=float(y[1] / y[2]), vs_markov=float(1 - x[0] / y[0]), guarded=float(g[0] / Th), guarded_rate=float(g[1] / g[2]), guarded_reduction=float(1 - g[0] / pe[0]), guarded_equal_rate=float(1 - g[0] / ge[0]))
        rows.append(r)
        if len(rows) % 10 == 1:
            print(len(rows), {a: (round(r[a]["reduction"], 3), round(r[a]["equal_rate"], 3), round(r[a]["vs_markov"], 3), round(r[a]["guarded_reduction"], 3)) for a in ("0.125", "0.25")}, flush=True)
    out = dict(seed=F.SEED, d=D, A=A, parts=NP, design_parts=ND, splits=len(rows), clips_per_part=np.bincount(p).tolist(), summary={}, rows=rows)
    for ab in map(str, BUDGETS):
        out["summary"][ab] = {k: dict(median=float(np.median(z)), p5=float(np.percentile(z, 5)), p95=float(np.percentile(z, 95)), min=float(min(z)), max=float(max(z)), share_positive=float(np.mean(np.array(z) > 0)))
                              for k in ("reduction", "equal_rate", "vs_markov", "guarded_reduction", "guarded_equal_rate", "rate") for z in [[r[ab][k] for r in rows]]}
        print(ab, {k: [round(v[q], 3) for q in ("median", "p5", "p95", "min", "share_positive")] for k, v in out["summary"][ab].items()}, flush=True)
    L.jdump("splits.json", out)


if __name__ == "__main__":
    main()
