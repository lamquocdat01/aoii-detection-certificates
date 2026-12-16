#!/usr/bin/env python3
"""Proposition 4 on the measured sojourn laws, periodic K = 8, d = 2: quantiles of the measured AoII (all slots, all
phases) against the bound.  Output: results/tail_bound.json"""
import math
import numpy as np
import fasteval as F
import kernels as R
import mixtures as L
import sojourns as SJ

K, D = 8, 2


def bound(n, pD, pS, lam, g=K):
    r = n // K - 2
    if r < 1:
        return 1.0
    return min(1.0, max(n - 1 - r * g, 0) * lam / 2 * (pD ** math.ceil(r / 2) * pS ** (r // 2) + pS ** math.ceil(r / 2) * pD ** (r // 2)))


def main():
    vids, keys, _, _ = R.setup(); Dl, Sl = SJ.sojourns(vids, keys); pD, pS = float((Dl == K).mean()), float((Sl == K).mean()); lam = float(2 / (Dl.mean() + Sl.mean())); ns = np.arange(1, 121); h = np.zeros(len(ns)); tot = 0; sup = 0
    for k in keys:
        g = vids[k]["g"]; n = len(g); t = np.arange(n)
        for p in range(K):
            w = t - D - p; xh = np.where(w >= 0, g[np.maximum(p + (w // K) * K, 0)], 0); m = xh != g; q = np.cumsum(m); A = (q - np.maximum.accumulate(np.where(~m, q, 0))) * m
            h += [(A >= v).sum() for v in ns]; tot += n; sup = max(sup, int(A.max()))
    emp = h / tot; b = np.array([bound(int(v), pD, pS, lam) for v in ns]); qt = lambda x, e: int(ns[np.flatnonzero(x <= e)[0]]) - 1
    out = dict(K=K, d=D, p_event=pD, p_silence=pS, lam=lam, sup=sup, holds=bool((emp <= b + 1e-15).all()), quantiles={str(e): dict(measured=qt(emp, e), bound=qt(b, e)) for e in (1e-2, 1e-3, 1e-4)}, n=ns, measured=emp, bound=b)
    L.jdump("tail_bound.json", out); print({k: v for k, v in out.items() if k not in ("n", "measured", "bound")})


main()
