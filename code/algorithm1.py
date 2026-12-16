#!/usr/bin/env python3
"""Coordinate-descent heuristic for the history-threshold class (Algorithm S1 of the supplement)."""
import numpy as np
import fasteval as F

LAMBDAS = np.geomspace(0.005, 5, 14)


class CD:
    """Algorithm 1 (coordinate descent on J + lam*a over table entries), cached, C = 3."""

    def __init__(self, pack, A, C=3, d=2):
        self.pack, self.A, self.C, self.d = pack, A, C, d
        self.kmin = max(1, d)
        self.cache = {}

    def ev_batch(self, tabs):
        new = [t for t in tabs if t not in self.cache]
        if new:
            arr = np.array(new, np.int64)
            s, n = F.eval_many(self.pack.g, self.pack.runend, self.pack.starts, self.pack.lens,
                               arr, self.C, self.d)
            for t, ss, nn in zip(new, s, n):
                self.cache[t] = (nn / self.pack.T, ss / self.pack.T)
        return [self.cache[t] for t in tabs]

    def descent(self, start, lam, sweeps=8):
        tab = tuple(int(v) for v in start)
        a, J = self.ev_batch([tab])[0]
        cur = J + lam * a
        rng_vals = range(self.kmin, self.A + 2)
        for _ in range(sweeps):
            improved = False
            for i in range(2 * self.C):
                cands = [tab[:i] + (v,) + tab[i + 1:] for v in rng_vals]
                res = self.ev_batch(cands)
                for t2, (a2, J2) in zip(cands, res):
                    val = J2 + lam * a2
                    if val < cur - 1e-12:
                        cur, tab, improved = val, t2, True
            if not improved:
                break
        return tab

    def bel_points(self):
        C = self.C
        tabs = [tuple([K0] * C + [K1] * C) for K0 in range(self.kmin, self.A + 2)
                for K1 in range(self.kmin, self.A + 2)]
        self.ev_batch(tabs)
        return tabs

    def algorithm1(self, rs, n_random=2, extra_starts=None):
        """starts = best BEL, best periodic, n_random seeded random tables."""
        C = self.C
        bel = self.bel_points()
        found = list(bel) + [tuple([K] * (2 * C)) for K in range(1, self.A + 2)]
        self.ev_batch(found)
        for lam in LAMBDAS:
            f = lambda t: self.cache[t][1] + lam * self.cache[t][0]
            b0 = min(bel, key=f)
            kp = min(range(self.kmin, self.A + 2), key=lambda K: f(tuple([K] * (2 * C))))
            starts = [] if extra_starts is not None else [b0, tuple([kp] * (2 * C))]
            if extra_starts is None:
                starts += [tuple(rs.integers(self.kmin, self.A + 2, 2 * C)) for _ in range(n_random)]
            else:
                starts += [extra_starts]
            for st in starts:
                found.append(self.descent(st, lam))
        pts = np.array([self.cache[t] for t in found])
        return found, pts[:, 0], pts[:, 1]
