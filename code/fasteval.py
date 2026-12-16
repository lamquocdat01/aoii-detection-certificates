#!/usr/bin/env python3
"""Event-driven replay of history-threshold schedules on the released traces.  seed = 42.

Conventions
  * every clip: first update at slot 0, the monitor shows 0 before the first delivery,
    constant delay d, X_u = 0 for u < 0
  * history-threshold table K(b, c): c = number of consecutive identical delivered values,
    capped at C; the next update comes K(b, c) slots after the current one
The replay walks the piecewise-constant display segment by segment, so one table costs
O(#updates + #transitions) instead of O(#slots).

Environment: AOII_DATA (trace table), AOII_RESULTS (output folder), AOII_CACHE (enumeration
arrays, about 4 GB).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

SEED = 42
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path(os.environ.get("AOII_DATA", REPO / "data" / "frame_scores.parquet"))
RESULTS = Path(os.environ.get("AOII_RESULTS", REPO / "results"))
CACHE = Path(os.environ.get("AOII_CACHE", REPO / "cache"))
for _p in (RESULTS, CACHE, REPO / "figures"):
    _p.mkdir(parents=True, exist_ok=True)
DATASETS = ("CDnet2014", "LASIESTA", "BMC")


def ram_guard(min_gb=6.0, wait_s=30, max_wait_s=3600):
    """Heavy jobs run only with >= 6 GB free RAM.  Pauses (re-checking
    every wait_s seconds) while free RAM is below the threshold; stops after max_wait_s."""
    import time as _t
    try:
        import psutil
    except Exception:
        return
    waited = 0
    while psutil.virtual_memory().available / 2 ** 30 < min_gb:
        if waited >= max_wait_s:
            free = psutil.virtual_memory().available / 2 ** 30
            raise SystemExit(f"RAM guard: only {free:.1f} GB free (< {min_gb} GB) for {waited} s; stopping")
        if waited == 0:
            print(f"RAM guard: free RAM below {min_gb} GB, pausing", flush=True)
        _t.sleep(wait_s)
        waited += wait_s


# ------------------------------------------------------------------ data
def load_corpus():
    fs = pd.read_parquet(DATA)
    fs = fs[fs.dataset.isin(DATASETS)].sort_values(["dataset", "video", "frame"])
    vids = {}
    for (ds, v), dd in fs.groupby(["dataset", "video"], sort=True):
        vids[(ds, str(v))] = dict(g=dd.g_t.values.astype(np.int8), S=dd.score.values.astype(np.float64))
    return vids


def split_train_test(keys):
    """60/40 split by video, seed 42; keys sorted as (dataset, video)."""
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(keys))
    ntr = int(round(0.6 * len(keys)))
    return [keys[i] for i in perm[:ntr]], [keys[i] for i in perm[ntr:]]


class Pack:
    """Concatenated clips with run-end pointers."""

    def __init__(self, vids, keys):
        gs = [vids[k]["g"] for k in keys]
        self.keys = list(keys)
        self.lens = np.array([len(g) for g in gs], np.int64)
        self.starts = np.concatenate(([0], np.cumsum(self.lens)[:-1])).astype(np.int64)
        self.g = np.concatenate(gs).astype(np.int8)
        self.T = int(self.lens.sum())
        # runend[t] = last index of the run of g containing t (within its clip)
        self.runend = np.empty(self.T, np.int64)
        for s0, L in zip(self.starts, self.lens):
            g = self.g[s0:s0 + L]
            re = np.empty(L, np.int64)
            re[L - 1] = L - 1
            for t in range(L - 2, -1, -1):
                re[t] = re[t + 1] if g[t] == g[t + 1] else t
            self.runend[s0:s0 + L] = re + s0

    def sub(self, idx):
        """per-clip arrays restricted to clip indices idx (for bootstrap)."""
        return self.starts[idx], self.lens[idx]


# ------------------------------------------------------------------ kernels
@njit(cache=True)
def _segment(g, runend, a, e, v, r, sumA, maxA):
    """display v on [a, e]; r = AoII at a-1.  Returns updated (r, sumA, maxA)."""
    p = a
    while p <= e:
        q = runend[p]
        if q > e:
            q = e
        L = q - p + 1
        if g[p] != v:
            sumA += L * r + L * (L + 1) // 2
            r += L
            if r > maxA:
                maxA = r
        else:
            r = 0
        p = q + 1
    return r, sumA, maxA


@njit(cache=True)
def eval_clip(g, runend, s0, L, tab, C, d):
    """One clip.  tab: int array (2*C,), tab[b*C + c-1].  Returns (sumA, nupd, maxA)."""
    sumA = 0
    maxA = 0
    r = 0
    end = s0 + L - 1
    # display 0 on [0, d-1]
    if d > 0:
        e0 = s0 + d - 1
        if e0 > end:
            e0 = end
        r, sumA, maxA = _segment(g, runend, s0, e0, 0, r, sumA, maxA)
    u = 0
    pb = -1
    c = 0
    nupd = 0
    while u < L:
        nupd += 1
        b = g[s0 + u]
        if b == pb:
            if c < C:
                c += 1
        else:
            c = 1
        pb = b
        nu = u + tab[b * C + c - 1]
        a = s0 + u + d
        e = s0 + nu + d - 1
        if e > end:
            e = end
        if a <= end:
            r, sumA, maxA = _segment(g, runend, a, e, b, r, sumA, maxA)
        u = nu
    return sumA, nupd, maxA


@njit(cache=True)
def eval_table(g, runend, starts, lens, tab, C, d):
    sumA = 0
    nupd = 0
    maxA = 0
    for i in range(starts.shape[0]):
        a, n, m = eval_clip(g, runend, starts[i], lens[i], tab, C, d)
        sumA += a
        nupd += n
        if m > maxA:
            maxA = m
    return sumA, nupd, maxA


@njit(cache=True)
def eval_table_perclip(g, runend, starts, lens, tab, C, d):
    n = starts.shape[0]
    sa = np.zeros(n, np.int64)
    nu = np.zeros(n, np.int64)
    for i in range(n):
        a, k, m = eval_clip(g, runend, starts[i], lens[i], tab, C, d)
        sa[i] = a
        nu[i] = k
    return sa, nu


@njit(parallel=True, cache=True)
def eval_many(g, runend, starts, lens, tabs, C, d):
    """tabs: (M, 2C) int array -> sumA (M,), nupd (M,)."""
    M = tabs.shape[0]
    out_s = np.zeros(M, np.int64)
    out_n = np.zeros(M, np.int64)
    for m in prange(M):
        s, n, _ = eval_table(g, runend, starts, lens, tabs[m], C, d)
        out_s[m] = s
        out_n[m] = n
    return out_s, out_n


@njit(parallel=True, cache=True)
def eval_enum(g, runend, starts, lens, vals, C, d, lo, hi):
    """Enumerate tables with index in [lo, hi) of the full product vals^(2C)."""
    V = vals.shape[0]
    P = 2 * C
    M = hi - lo
    out_s = np.zeros(M, np.int64)
    out_n = np.zeros(M, np.int64)
    for m in prange(M):
        idx = lo + m
        tab = np.empty(P, np.int64)
        for k in range(P - 1, -1, -1):
            tab[k] = vals[idx % V]
            idx //= V
        s, n, _ = eval_table(g, runend, starts, lens, tab, C, d)
        out_s[m] = s
        out_n[m] = n
    return out_s, out_n


def index_to_table(idx, vals, C):
    P = 2 * C
    V = len(vals)
    tab = np.empty(P, np.int64)
    for k in range(P - 1, -1, -1):
        tab[k] = vals[idx % V]
        idx //= V
    return tab


# ------------------------------------------------------------------ helpers
def periodic_table(K, C):
    return np.full(2 * C, K, np.int64)


def evaluate(pack, tab, C, d):
    s, n, m = eval_table(pack.g, pack.runend, pack.starts, pack.lens, np.asarray(tab, np.int64), C, d)
    return dict(activation=n / pack.T, mean_aoii=s / pack.T, sup_aoii=int(m), sumA=int(s), nupd=int(n))


def lower_hull(a, J):
    """indices of the lower-left convex hull (decreasing part), a ascending."""
    order = np.lexsort((J, a))
    H = []
    for i in order:
        while len(H) >= 2:
            i1, i2 = H[-2], H[-1]
            if (J[i2] - J[i1]) * (a[i] - a[i1]) >= (J[i] - J[i1]) * (a[i2] - a[i1]):
                H.pop()
            else:
                break
        H.append(i)
    out = []
    for i in H:
        if not out or J[i] < J[out[-1]]:
            out.append(i)
    return np.array(out, np.int64)


def hull_value(a, J, abar, tol=0.002):
    """deterministic best (a <= abar + tol) and hull (time-sharing) value at abar."""
    a = np.asarray(a, float); J = np.asarray(J, float)
    feas = np.flatnonzero(a <= abar + tol)
    if feas.size == 0:
        return None
    i_det = feas[np.argmin(J[feas])]
    H = lower_hull(a, J)
    rnd = None
    for i1, i2 in zip(H[:-1], H[1:]):
        if a[i1] <= abar <= a[i2]:
            th = (abar - a[i1]) / (a[i2] - a[i1]) if a[i2] > a[i1] else 0.0
            rnd = dict(J=(1 - th) * J[i1] + th * J[i2], lo=int(i1), hi=int(i2), theta=th)
    if rnd is None or J[i_det] <= rnd["J"]:
        rnd = dict(J=float(J[i_det]), lo=int(i_det), hi=int(i_det), theta=0.0)
    return dict(det_J=float(J[i_det]), det_a=float(a[i_det]), det=int(i_det), rnd=rnd)


def run_bound(K, kappa, kappa_min, N, d):
    """Corollary 3 (Corollary 2 if kappa = kappa_min = K): longest run of wrong display with N transitions, d >= 1."""
    return N // 2 * kappa + (N - 1) // 2 * kappa_min + K + d - 1
