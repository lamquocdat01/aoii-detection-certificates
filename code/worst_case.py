#!/usr/bin/env python3
"""Longest run of wrong belief of the reported schedules with at most N transitions, over ALL state sequences:
exhaustive search of the finite joint state graph of source, schedule and monitor, compared with Corollary 3 (tables)
and Corollary 2 (periodic).  d = 2.  Output: results/worst_case.json"""
import json
import sys
from functools import lru_cache
import fasteval as F

sys.setrecursionlimit(1000000)


def exact_runs(tab, C, d, Nmax):
    """Longest run with at most N transitions in (s-d, t], N = 1..Nmax, over ALL sources.

    State at slot t (after everything at t happened):
      x     X_t
      age   t - (last update), update at age 0
      b, c  value and repeat count of the last update
      pipe  tuple of samples in flight: (slots until delivery, value), each in 1..d
      disp  display at t
      tr    tuple of d-1 flags: transition at t, t-1, ..., t-d+2
    """
    K = lambda b, c: tab[b * C + c - 1]

    def step(st, flip):
        x, age, b, c, pipe, disp, tr = st
        x2 = x ^ flip
        np_, d2 = [], disp
        for (w, v) in pipe:
            if w == 1:
                d2 = v
            else:
                np_.append((w - 1, v))
        if b < 0:                      # before the first update (phase handled by the caller)
            raise RuntimeError
        if age + 1 == K(b, c):
            b2 = x2
            c2 = min(C, c + 1) if b2 == b else 1
            age2 = 0
            np_.append((d, x2))
        else:
            b2, c2, age2 = b, c, age + 1
        tr2 = ((flip,) + tr)[:max(0, d - 1)]
        return (x2, age2, b2, c2, tuple(np_), d2, tr2)

    # reachable states from "constant past" (every schedule phase is covered because the
    # source is free before the run); start with an update of value v after a constant past
    start = set()
    for v in (0, 1):
        for c in range(1, C + 1):
            start.add((v, 0, v, c, ((d, v),), v, (0,) * max(0, d - 1)))
    seen = set(start)
    stack = list(start)
    while stack:
        st = stack.pop()
        for f in (0, 1):
            s2 = step(st, f)
            if s2 not in seen:
                seen.add(s2)
                stack.append(s2)

    @lru_cache(maxsize=None)
    def ext(st, budget):
        """longest continuation (extra slots) of a run currently at st, using <= budget flips"""
        best = 0
        for f in (0, 1):
            if f > budget:
                continue
            s2 = step(st, f)
            if s2[5] != s2[0]:
                best = max(best, 1 + ext(s2, budget - f))
        return best

    best = [0] * (Nmax + 1)
    for st in seen:
        if st[5] != st[0]:
            continue                    # need a match at s-1
        for f in (0, 1):
            s2 = step(st, f)
            if s2[5] == s2[0]:
                continue
            # transitions in (s-d, s]
            n0 = f + sum(st[6][:d - 1])
            for N in range(max(1, n0), Nmax + 1):
                best[N] = max(best[N], 1 + ext(s2, N - n0))
    return best[1:], len(seen)


def main():
    D = json.load(open(F.RESULTS / "design.json", encoding="utf-8"))["designs"]; rows = []; d, Nmax = 2, 8
    for A, ab in ((7, 0.25), (15, 0.125), (15, 0.25), (15, 0.5)):
        x = D[f"d2|train|{A}|{ab}"]
        for t in dict.fromkeys((tuple(x["lo"]), tuple(x["hi"]))):
            rows.append((A, ab, t, 3))
    rows += [(K - 1, 1 / K, (K, K), 1) for K in (2, 4, 8)]; out = []
    for A, ab, t, C in rows:
        ex, ns = exact_runs(t, C, d, Nmax); K = max(t); kap, kmn = max(t[0], t[C]), min(t[0], t[C])
        bound = [F.run_bound(K, kap, kmn, N, d) for N in range(1, Nmax + 1)]
        out.append(dict(A=A, abar=ab, table=t, K=K, kappa=kap, kappa_min=kmn, states=ns, exact=ex, bound=bound, holds=all(e <= b for e, b in zip(ex, bound)), attained=ex == bound))
        print(out[-1])
    json.dump(dict(d=d, rows=out), open(F.RESULTS / "worst_case.json", "w", encoding="utf-8"), indent=1)


main()
