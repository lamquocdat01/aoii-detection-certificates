#!/usr/bin/env python3
"""Design and evaluation of schedule mixtures on top of the exhaustive group sums.  seed = 42."""
from __future__ import annotations

import json

import numpy as np
from numba import njit

import fasteval as F
import kernels as R

CFG5 = ((7, 0.125), (7, 0.25), (15, 0.125), (15, 0.25), (15, 0.5))
CFG4 = CFG5[1:]
NBOOT = 2000
BGRID = (1, 2, 4, 8, 16, 32)


class Enum:
    """exhaustive table sums at delay d, restricted to a union of groups."""

    def __init__(self, d, name=None):
        base = R.CACHE / (name or f"enum_corpus_d{d}")
        self.meta = json.load(open(str(base) + ".json", encoding="utf-8"))
        self.mm = np.load(str(base) + ".npy", mmap_mode="r")
        self.vals = np.array(self.meta["vals"]); self.d = d
        self.lab = [tuple(x) if isinstance(x, list) else x for x in self.meta["groups"]]
        self.M = len(self.mm); V = len(self.vals)
        idx = np.arange(self.M); dig = np.empty((6, self.M), np.int8)
        for k in range(5, -1, -1):
            dig[k] = self.vals[idx % V]; idx //= V
        self.dig = dig; self.mx = dig.max(0)
        self._c = {}

    def sums(self, sel):
        """sel: predicate on group labels (dataset, split, density)."""
        js = tuple(j for j, l in enumerate(self.lab) if sel(l))
        if js not in self._c:
            if len(self._c) > 2:
                self._c.pop(next(iter(self._c)))
            o = np.zeros((self.M, 3), np.int64)
            for lo in range(0, self.M, 10 ** 6):
                b = self.mm[lo:lo + 10 ** 6]
                for j in js:
                    o[lo:lo + 10 ** 6] += b[:, j, :]
            self._c[js] = (o, sum(self.meta["slots"][j] for j in js), sum(self.meta["clips"][j] for j in js))
        return self._c[js]

    def tab(self, i):
        return tuple(int(v) for v in self.dig[:, i])

    def design(self, sel, A, ab, conv="P3"):
        o, T, n = self.sums(sel)
        ok = np.flatnonzero(self.mx <= A + 1)
        S, N, U = o[ok, 0], o[ok, 1], o[ok, 2]
        c = R.slack(N, U, T, n, ab, conv)
        m = R.best_mix(S, c)
        if m is None:
            return None

        def tie(i):
            q = np.flatnonzero((S == S[i]) & (np.abs(c - c[i]) < 1e-9))
            return min(q, key=lambda k: (N[k] / max(U[k], 1), R.eff_C(self.dig[:, ok[k]]), k))
        lo, hi = tie(m[1]), tie(m[2]); th = m[3]
        i = tie(R.best_det(S, c))
        return dict(A=A, abar=ab, d=self.d, lo=self.tab(ok[lo]), hi=self.tab(ok[hi]), theta=th,
                    J=m[0] / T, rate=float(((1 - th) * N[lo] + th * N[hi]) / ((1 - th) * U[lo] + th * U[hi])),
                    rate_lo=float(N[lo] / U[lo]), rate_hi=float(N[hi] / U[hi]), J_lo=float(S[lo] / T), J_hi=float(S[hi] / T),
                    det=self.tab(ok[i]), det_J=float(S[i] / T), det_rate=float(N[i] / U[i]), n_tables=int(len(ok)))


# ---------------------------------------------------------------- per-clip evaluation of mixtures
def mix_pc(pack, ds, d=None):
    d = ds["d"] if d is None else d
    return (1 - ds["theta"]) * R.pc(pack, ds["lo"], d) + ds["theta"] * R.pc(pack, ds["hi"], d)


def J(o, pack):
    return float(o[0].sum() / pack.T)


def rate(o):
    return float(o[1].sum() / o[2].sum())


def boot_W(n, nboot=NBOOT, seed=F.SEED):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(nboot)]).astype(float)


def at_rate(fam, w, r):
    """value (sum S) at interval rate r of a family fam = (n_designs, 3, n_clips) under clip weights w,
    by per-clip time sharing; None if every design exceeds r."""
    s = fam @ w                                         # (n_designs, 3)
    m = R.best_mix(s[:, 0], s[:, 1] - r * s[:, 2])
    return None if m is None else m[0]


def ci(x):
    x = np.asarray([np.nan if v is None else v for v in x], float)
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def per_family(pack, A, d):
    return np.stack([R.pc(pack, (K, K), d) for K in range(max(1, d), A + 2)]).astype(float)


def compare(o, ref, pack, W):
    """mean AoII of o minus ref (per-clip arrays) with bootstrap CI, and the relative gain of o."""
    L = pack.lens.astype(float); den = W @ L
    diff = (W @ (o[0] - ref[0])) / den; g = 1 - (W @ o[0]) / (W @ ref[0])
    return dict(diff=float((o[0] - ref[0]).sum() / pack.T), ci95=ci(diff), gain=float(1 - o[0].sum() / ref[0].sum()), gain_ci95=ci(g))


def vs_family(o, fam, pack, W):
    """o against a family at o's own realised interval rate (re-matched in every resample)."""
    one = np.ones(len(pack.lens)); L = pack.lens.astype(float)

    def f(w):
        v = at_rate(fam, w, (o[1] @ w) / (o[2] @ w))
        return (None, None) if v is None else ((o[0] @ w - v) / (w @ L), 1 - (o[0] @ w) / v)
    p = f(one); b = [f(w) for w in W]
    return dict(diff=p[0], ci95=ci([x[0] for x in b]), gain=p[1], gain_ci95=ci([x[1] for x in b]),
                ref_J=None if p[0] is None else float(o[0].sum() / pack.T - p[0]))


# ---------------------------------------------------------------- guard chosen on the design traces
def guard_design(pack, ds, A, ab, d):
    best = None; grid = []
    for B in BGRID:
        for nm in ("lo", "hi"):
            o = R.pc_guard(pack, ds[nm], d, A + 1, ab, B)
            grid.append(dict(B=B, base=nm, table=ds[nm], J=J(o, pack), rate=rate(o)))
            if best is None or grid[-1]["J"] < best["J"] - 1e-12:
                best = grid[-1]
    return dict(**best, A=A, abar=ab, d=d, grid=grid)


def guard_pc(pack, gd, d=None):
    return R.pc_guard(pack, gd["table"], gd["d"] if d is None else d, gd["A"] + 1, gd["abar"], gd["B"]).astype(float)


# ---------------------------------------------------------------- slot-level simulator (delay jitter, errors, guard)
@njit(cache=True)
def sim(g, tab, C, K, dmin, dmax, em, ef, dref, p, m, Bm, seed):
    """as slotsim.sim_clip, plus the token guard (m = 0: off) and the last-update slot."""
    np.random.seed(seed)
    T = g.shape[0]
    arr = np.full(T, -1, np.int64); y = np.zeros(T, np.int8)
    u = 0; pb = -1; c = 0; n = 0; last = 0; q = 0
    while u < T:
        n += 1; last = u
        e = np.random.random()
        y[u] = (0 if e < em else 1) if g[u] == 1 else (1 if e < ef else 0)
        du = dmin if dmax == dmin else dmin + np.random.randint(0, dmax - dmin + 1)
        if u + du < T and u > arr[u + du]:
            arr[u + du] = u
        b = y[u]
        if b == pb:
            c = c + 1 if c < C else C
        else:
            c = 1
        pb = b
        k = tab[b * C + c - 1]
        if k < du:
            k = du
        if m > 0:
            w = 0 if q >= m else (m - q + p - 1) // p
            k = min(K, max(k, w)); q = min(Bm, q + p * k) - m
        u += k
    A = np.zeros(T, np.int64); Al = np.zeros(T, np.int64)
    cur = -1; disp = 0; a_ = 0; al = 0
    for t in range(T):
        if arr[t] > cur:
            cur = arr[t]; disp = y[cur]
        a_ = a_ + 1 if disp != g[t] else 0; A[t] = a_
        ref = g[t - dref] if t >= dref else 0
        al = al + 1 if disp != ref else 0; Al[t] = al
    return A, Al, n - 1, last


def run(pack, tab, K, dmin, dmax=None, em=0.0, ef=0.0, dref=None, guard=None, seed=F.SEED):
    dmax = dmin if dmax is None else dmax; dref = dmax if dref is None else dref
    tab = np.asarray(tab, np.int64); C = len(tab) // 2
    p, m, Bm = 0, 0, 0
    if guard is not None:
        p, m = R.frac(guard["abar"]); Bm = int(guard["B"] * m)
    As, Als = [], []; o = np.zeros((3, len(pack.lens)), float)
    for i, (s, L) in enumerate(zip(pack.starts, pack.lens)):
        A, Al, n, last = sim(pack.g[s:s + L], tab, C, K, dmin, dmax, em, ef, dref, p, m, Bm, seed + i)
        As.append(A); Als.append(Al); o[:, i] = A.sum(), n, last
    return np.concatenate(As), np.concatenate(Als), o


def mix_run(pack, ds, K, **kw):
    """mixture: exact weights on the two traces. Returns list of (weight, A, Alag, per-clip)."""
    if ds["theta"] == 0 or ds["lo"] == ds["hi"]:
        return [(1.0, *run(pack, ds["lo"], K, **kw))]
    return [(1 - ds["theta"], *run(pack, ds["lo"], K, **kw)), (ds["theta"], *run(pack, ds["hi"], K, **kw))]


def wq(parts, idx, q):
    """quantile of the weighted mixture of slot values."""
    mx = max(int(p[idx].max()) for p in parts)
    h = sum(p[0] * np.bincount(p[idx], minlength=mx + 1) / len(p[idx]) for p in parts)
    return int(np.searchsorted(np.cumsum(h), q - 1e-12))


def stats(parts, pack):
    o = sum(p[0] * p[3] for p in parts)
    return dict(J=J(o, pack), a=rate(o), supA=max(int(p[1].max()) for p in parts), supAlag=max(int(p[2].max()) for p in parts),
                p99=wq(parts, 1, .99), p999=wq(parts, 1, .999), p99_lag=wq(parts, 2, .99), p999_lag=wq(parts, 2, .999)), o


def jdump(name, obj):
    json.dump(obj, open(F.RESULTS / name, "w", encoding="utf-8"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
