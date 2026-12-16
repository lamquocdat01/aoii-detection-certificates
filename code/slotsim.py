#!/usr/bin/env python3
"""Slot-level replay with full traces.  seed = 42.

Generalises fasteval.eval_clip (which it reproduces exactly for constant delay, exact verdicts, phase 0;
checked in __main__):
  * per-update delay d_u uniform on {dmin..dmax}; the monitor keeps the newest sample
  * the scheduler decides the next update when the verdict of the current one has been delivered:
    next = u + max(K(b,c), d_u)
  * erroneous verdicts: y_u = 1 - X_u w.p. eps_miss (X_u = 1) or eps_fa (X_u = 0); the table and the
    display both use y_u
  * phase: after the update at slot 0 the first gap is replaced by `first_gap` if first_gap > 0
Outputs per slot: true AoII A_t, lagged AoII w.r.t. the reference X_{t-dref}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fasteval as F  # noqa: E402


@njit(cache=True)
def sim_clip(g, tab, C, dmin, dmax, eps_miss, eps_fa, first_gap, dref, seed):
    np.random.seed(seed)
    T = g.shape[0]
    arr_u = np.full(T, -1, np.int64)            # newest sampling time arriving at slot t
    s = np.zeros(T, np.int8)
    y = np.zeros(T, np.int8)
    u = 0
    pb = -1
    c = 0
    first = True
    nupd = 0
    while u < T:
        nupd += 1
        s[u] = 1
        e = np.random.random()
        if g[u] == 1:
            y[u] = 0 if e < eps_miss else 1
        else:
            y[u] = 1 if e < eps_fa else 0
        du = dmin
        if dmax > dmin:
            du = dmin + np.random.randint(0, dmax - dmin + 1)
        a = u + du
        if a < T and u > arr_u[a]:
            arr_u[a] = u
        b = y[u]
        if b == pb:
            c = c + 1 if c < C else C
        else:
            c = 1
        pb = b
        k = tab[b * C + c - 1]
        if first and first_gap > 0:
            k = first_gap
        first = False
        if k < du:
            k = du
        u += k
    A = np.zeros(T, np.int64)
    Al = np.zeros(T, np.int64)
    cur = -1
    disp = 0
    a_ = 0
    al = 0
    for t in range(T):
        if arr_u[t] > cur:
            cur = arr_u[t]
            disp = y[cur]
        a_ = a_ + 1 if disp != g[t] else 0
        A[t] = a_
        ref = g[t - dref] if t - dref >= 0 else 0
        al = al + 1 if disp != ref else 0
        Al[t] = al
    return A, Al, nupd


def run(pack, tab, C, dmin, dmax=None, eps_miss=0.0, eps_fa=0.0, first_gap=0, dref=None, seed=42):
    """concatenated traces over the clips of `pack` + number of updates."""
    dmax = dmin if dmax is None else dmax
    dref = dmax if dref is None else dref
    tab = np.asarray(tab, np.int64)
    As, Als, n = [], [], 0
    for i, (st, L) in enumerate(zip(pack.starts, pack.lens)):
        A, Al, k = sim_clip(pack.g[st:st + L], tab, C, dmin, dmax, eps_miss, eps_fa, first_gap, dref, seed + i)
        As.append(A); Als.append(Al); n += k
    return np.concatenate(As), np.concatenate(Als), n


def run_perclip(pack, tab, C, **kw):
    """per-clip (sumA, nupd) for bootstrap / hull use."""
    S = np.zeros(len(pack.starts), np.int64); N = np.zeros_like(S)
    dmin = kw.pop("dmin"); dmax = kw.pop("dmax", None); dmax = dmin if dmax is None else dmax
    dref = kw.pop("dref", None); dref = dmax if dref is None else dref
    seed = kw.pop("seed", 42)
    tab = np.asarray(tab, np.int64)
    for i, (st, L) in enumerate(zip(pack.starts, pack.lens)):
        A, Al, k = sim_clip(pack.g[st:st + L], tab, C, dmin, dmax, kw.get("eps_miss", 0.0), kw.get("eps_fa", 0.0),
                            kw.get("first_gap", 0), dref, seed + i)
        S[i] = A.sum(); N[i] = k
    return S, N


def runs_vs_N(g, A, starts, lens, d):
    """for every maximal run of A > 0 (true AoII) -> (length, #transitions of g in (s-d, t]),
    with the padding X_u = 0 for u < 0 inside each clip."""
    out = []
    for st, L in zip(starts, lens):
        gg = g[st:st + L]; AA = A[st:st + L]
        pad = np.concatenate((np.zeros(d + 1, np.int8), gg))
        tr = np.flatnonzero(np.diff(pad)) + 1 - (d + 1)      # transition slots (can be < 0? no: >= -d)
        ends = np.flatnonzero((AA > 0) & np.concatenate((AA[1:] == 0, [True])))
        for e in ends:
            n = int(AA[e]); s = e - n + 1
            N = int(((tr > s - d) & (tr <= e)).sum())
            out.append((n, N))
    return np.array(out, np.int64).reshape(-1, 2)


if __name__ == "__main__":
    vids = F.load_corpus(); keys = sorted(vids)
    pk = F.Pack(vids, keys)
    rng = np.random.default_rng(F.SEED)
    bad = 0
    for _ in range(30):
        C = 3; d = int(rng.integers(0, 4))
        tab = rng.integers(max(1, d), 17, 2 * C)
        A, Al, n = run(pk, tab, C, d)
        ref = F.evaluate(pk, tab, C, d)
        bad += int(A.sum() != ref["sumA"] or n != ref["nupd"] or A.max() != ref["sup_aoii"])
    print("mismatches vs fasteval:", bad, "of 30")
