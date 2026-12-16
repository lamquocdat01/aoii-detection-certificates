#!/usr/bin/env python3
"""Replay kernels with update counts, exhaustive group sums, two-schedule mixtures and the budget guard.

Budget conventions (pooled over the clips i of a trace set; every schedule updates at slot 0):
  P3 : sum (n_i - 1) / sum U_i <= abar     interval rate, the convention of the paper
       U_i = slot of the last update of clip i, so the left side is 1 / (mean completed gap)
  P1 : sum n_i / sum T_i <= abar           first update counted
  P2 : sum (n_i - 1) / sum T_i <= abar     first update not counted
  old: sum n_i / sum T_i <= abar + 0.002   convention of release 1.1.0
Under P3 the constraint sum[(n_i-1) - abar U_i] <= 0 is linear under a per-clip draw between schedules.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fasteval as F  # noqa: E402

CACHE = F.CACHE
CH = 3


@njit(cache=True)
def eval_clip2(g, runend, s0, L, tab, C, d):
    """(sumA, number of updates after the warm start, slot of the last update)."""
    sumA = 0; r = 0; mx = 0
    end = s0 + L - 1
    if d > 0:
        r, sumA, mx = F._segment(g, runend, s0, min(s0 + d - 1, end), 0, r, sumA, mx)
    u = 0; pb = -1; c = 0; n = 0; last = 0
    while u < L:
        n += 1; last = u
        b = g[s0 + u]
        if b == pb:
            if c < C:
                c += 1
        else:
            c = 1
        pb = b
        nu = u + tab[b * C + c - 1]
        a = s0 + u + d
        e = min(s0 + nu + d - 1, end)
        if a <= end:
            r, sumA, mx = F._segment(g, runend, a, e, b, r, sumA, mx)
        u = nu
    return sumA, n - 1, last


@njit(cache=True)
def perclip(g, runend, starts, lens, tab, C, d):
    m = starts.shape[0]
    o = np.zeros((3, m), np.int64)
    for i in range(m):
        o[0, i], o[1, i], o[2, i] = eval_clip2(g, runend, starts[i], lens[i], tab, C, d)
    return o


@njit(parallel=True, cache=True)
def enum_groups(g, runend, starts, lens, grp, G, vals, C, d, lo, hi):
    """tables lo..hi-1 of vals^(2C) -> int32 (hi-lo, G, 3) group sums of (sumA, n-1, last)."""
    V = vals.shape[0]; P = 2 * C; M = hi - lo
    out = np.zeros((M, G, 3), np.int32)
    for m in prange(M):
        idx = lo + m
        tab = np.empty(P, np.int64)
        for k in range(P - 1, -1, -1):
            tab[k] = vals[idx % V]; idx //= V
        for i in range(starts.shape[0]):
            a, n, u = eval_clip2(g, runend, starts[i], lens[i], tab, C, d)
            j = grp[i]
            out[m, j, 0] += a; out[m, j, 1] += n; out[m, j, 2] += u
    return out


@njit(parallel=True, cache=True)
def eval_tabs(g, runend, starts, lens, tabs, C, d):
    M = tabs.shape[0]
    out = np.zeros((M, 3), np.int64)
    for m in prange(M):
        for i in range(starts.shape[0]):
            a, n, u = eval_clip2(g, runend, starts[i], lens[i], tabs[m], C, d)
            out[m, 0] += a; out[m, 1] += n; out[m, 2] += u
    return out


def pc(pack, tab, d, C=None):
    tab = np.asarray(tab, np.int64)
    return perclip(pack.g, pack.runend, pack.starts, pack.lens, tab, len(tab) // 2 if C is None else C, d)


def tabs_sums(pack, tabs, d):
    tabs = np.asarray(tabs, np.int64)
    return eval_tabs(pack.g, pack.runend, pack.starts, pack.lens, tabs, tabs.shape[1] // 2, d)


# ------------------------------------------------------------------ optimum under a linear budget
def slack(N, U, T, nclip, abar, conv="P3"):
    """budget excess c(pi); feasible iff c <= 0; linear under per-clip time sharing."""
    if conv == "P3":
        return N - abar * U
    if conv == "P2":
        return N - abar * T
    if conv == "P1":
        return N + nclip - abar * T
    if conv == "old":
        return N + nclip - (abar + 0.002) * T
    raise ValueError(conv)


def best_mix(S, c):
    """min of S over mixtures with mean excess <= 0 -> (value, i_lo, i_hi, theta) or None.
    theta = probability of i_hi (the schedule that exceeds the budget)."""
    S = np.asarray(S, float); c = np.asarray(c, float)
    eps = 1e-9
    feas = c <= eps
    if not feas.any():
        return None
    order = np.lexsort((S, c))
    run = np.minimum.accumulate(S[order])
    keep = np.concatenate(([True], S[order][1:] < run[:-1]))
    P = order[keep]                                    # Pareto front, c ascending, S strictly decreasing
    H = []
    for i in P:
        while len(H) >= 2 and (S[H[-1]] - S[H[-2]]) * (c[i] - c[H[-2]]) >= (S[i] - S[H[-2]]) * (c[H[-1]] - c[H[-2]]):
            H.pop()
        H.append(int(i))
    lo = [i for i in H if c[i] <= eps][-1]
    hi = next((i for i in H if c[i] > eps), None)
    if hi is None or abs(c[lo]) <= eps:
        return float(S[lo]), lo, lo, 0.0
    th = -c[lo] / (c[hi] - c[lo])
    return float((1 - th) * S[lo] + th * S[hi]), lo, hi, float(th)


def best_det(S, c):
    S = np.asarray(S, float); ok = np.flatnonzero(np.asarray(c) <= 1e-9)
    return None if ok.size == 0 else int(ok[np.argmin(S[ok])])


def eff_C(tab):
    t = np.asarray(tab).reshape(2, -1)
    if t.shape[1] == 3:
        if (t[:, 2] != t[:, 1]).any():
            return 3
        return 2 if (t[:, 1] != t[:, 0]).any() else 1
    return t.shape[1]


# ------------------------------------------------------------------ split / groups
def setup():
    vids = F.load_corpus(); keys = sorted(vids)
    train, test = F.split_train_test(keys)
    return vids, keys, train, test


def groups(vids, keys, train):
    """finest partition needed: dataset x split x sparse."""
    tr = set(train)
    lab = [(k[0], "train" if k in tr else "test", "sparse" if vids[k]["g"].mean() < 0.3 else "dense") for k in keys]
    uniq = sorted(set(lab))
    return np.array([uniq.index(x) for x in lab], np.int64), uniq


# ------------------------------------------------------------------ token-bucket guard
@njit(cache=True)
def sched_guard(g, tab, C, K, p, m, Bm, q0):
    """Guarded schedule on one clip; returns the update slots.  Level in units of 1/m token:
    refill p per slot (abar = p/m), cap Bm = B*m, an update costs m.  After an update at u with
    verdict (b,c): next update at the first slot v >= u + K(b,c) with level >= m, at the latest u + K."""
    T = g.shape[0]
    out = np.empty(T, np.int64); n = 0
    u = 0; pb = -1; c = 0; q = q0
    while u < T:
        out[n] = u; n += 1
        b = g[u]
        if b == pb:
            if c < C:
                c += 1
        else:
            c = 1
        pb = b
        k = tab[b * C + c - 1]
        need = m - q
        w = 0 if need <= 0 else (need + p - 1) // p
        if w > k:
            k = w
        if k > K:
            k = K
        q = min(Bm, q + p * k) - m
        u += k
    return out[:n]


def frac(abar, maxden=1000):
    f = Fraction(abar).limit_denominator(maxden)
    return f.numerator, f.denominator


@njit(cache=True)
def replay(g, runend, s0, L, ups, d):
    """sumA of an explicit schedule on one clip (run-jump)."""
    sumA = 0; r = 0; mx = 0; end = s0 + L - 1
    if d > 0:
        r, sumA, mx = F._segment(g, runend, s0, min(s0 + d - 1, end), 0, r, sumA, mx)
    for i in range(len(ups)):
        a = s0 + ups[i] + d
        e = end if i + 1 == len(ups) else min(s0 + ups[i + 1] + d - 1, end)
        if a <= end:
            r, sumA, mx = F._segment(g, runend, a, e, g[s0 + ups[i]], r, sumA, mx)
    return sumA


def pc_guard(pack, tab, d, K, abar, B, q0=0):
    """per-clip (sumA, n-1, last) of the guarded table."""
    tab = np.asarray(tab, np.int64); C = len(tab) // 2
    p, m = frac(abar)
    o = np.zeros((3, len(pack.starts)), np.int64)
    for i, (s0, L) in enumerate(zip(pack.starts, pack.lens)):
        ups = sched_guard(pack.g[s0:s0 + L], tab, C, K, p, m, int(B * m), q0)
        o[0, i] = replay(pack.g, pack.runend, s0, L, ups, d); o[1, i] = len(ups) - 1; o[2, i] = ups[-1]
    return o


if __name__ == "__main__":
    # self-checks: eval_clip2 == fasteval, guard replay == eval_clip2 when the bucket never binds
    vids, keys, train, test = setup()
    pk = F.Pack(vids, test)
    rng = np.random.default_rng(F.SEED)
    for d in (0, 2, 3):
        for _ in range(30):
            t = rng.integers(max(1, d), 17, 6)
            o = pc(pk, t, d); e = F.evaluate(pk, t, 3, d)
            assert o[0].sum() == e["sumA"] and o[1].sum() + len(pk.lens) == e["nupd"]
            x = pc_guard(pk, t, d, 16, 1.0, 10 ** 6)
            assert (x == o).all()
    for ab in (0.125, 0.25, 0.5):
        for _ in range(30):
            K = int(rng.integers(int(1 / ab), 17)); B = int(rng.integers(1, 9))
            t = rng.integers(2, K + 1, 6)
            x = pc_guard(pk, t, 2, K, ab, B)
            assert (x[1] <= ab * x[2] + 1e-9).all()
    print("core self-checks pass")
