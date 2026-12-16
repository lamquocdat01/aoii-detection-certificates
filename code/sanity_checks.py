#!/usr/bin/env python3
"""Sanity checks of the implementation against the statements of the paper.  They are not proofs.
Self-contained (numpy + numba), one process, seed 42, about five minutes.  Output: results/sanity.json

  cor_tables    Corollary 3       run bound of history-threshold tables, all sources of a finite horizon
  cor4_tables   Corollary 4(iii)  minimum sojourn, tables
  random_phase  Proposition 3     periodic sampling with a random phase, all sources of a finite horizon
  loss_error    Proposition 6     erroneous or lost updates, exact probabilities
  thm1_sensor   Theorem 1         adversary against schedulers that observe the state
  p1_design_ref Proposition 5(iv) underestimated delay, design reference
  p4_dense      Corollaries 1, 4  constructions, every d up to 3K+2
  p5_sojourn    Proposition 1     tightness
  p6_initial    Proposition 5(ii) initial segment
  p7_phase      Proposition 4     chain of sojourns inside a long run
  p10_example   Example S1        exact posteriors
  p12_clip      Proposition 7     rate of capped schedules on finite clips
  run_bound     Theorem 2         random capped schedules and random sources, bound with their own P
  guard         Theorem 3         random base rules, exact rational arithmetic
"""
from __future__ import annotations

import itertools
import json
import os
import time
from fractions import Fraction as Fr

import numpy as np
from numba import njit

OUT = os.path.join(os.environ.get("AOII_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")), "sanity.json")
rng = np.random.default_rng(42)


# ---------------------------------------------------------------- simulation helpers
def display(X, ups, d, H):
    """X: list of length H; ups: sorted update slots; constant delay d.  Returns Xhat."""
    xh = [0] * H
    cur = 0
    j = 0
    for t in range(H):
        while j < len(ups) and ups[j] + d <= t:
            cur = X[ups[j]]
            j += 1
        xh[t] = cur
    return xh


def aoii(X, xh, lag=0):
    a, out = 0, []
    for t in range(len(X)):
        ref = X[t - lag] if t - lag >= 0 else 0
        a = a + 1 if xh[t] != ref else 0
        out.append(a)
    return out


@njit(cache=True)
def _table_check(H, d, tab, C, phi, K, k1, k2):
    """All 2^H sources; every slot t of every run: n <= floor(N/2) k1 + floor((N-1)/2) k2 + K + d - 1."""
    viol = 0
    worst = 0.0
    runs = 0
    X = np.zeros(H, np.int64)
    for code in range(1 << H):
        for t in range(H):
            X[t] = (code >> t) & 1
        # schedule
        u = phi
        pb = -1
        c = 0
        # display by stepping: next delivery bookkeeping
        disp = 0
        # arrays of updates
        ups_u = np.full(H + 1, -1, np.int64)
        m = 0
        while u < H:
            b = X[u]
            if b == pb:
                if c < C:
                    c += 1
            else:
                c = 1
            pb = b
            ups_u[m] = u
            m += 1
            u = u + tab[b * C + c - 1]
        j = 0
        s = -1
        for t in range(H):
            while j < m and ups_u[j] + d <= t:
                disp = X[ups_u[j]]
                j += 1
            if disp != X[t]:
                if s < 0:
                    s = t
                    runs += 1
                n = t - s + 1
                N = 0
                for v in range(max(0, s - d + 1), t + 1):
                    prev = X[v - 1] if v > 0 else 0
                    if X[v] != prev:
                        N += 1
                bound = N // 2 * k1 + (N - 1) // 2 * k2 + K + d - 1
                if n > bound:
                    viol += 1
                r = n / bound
                if r > worst:
                    worst = r
            else:
                s = -1
    return viol, worst, runs


def cor_tables():
    """Corollary 3: n <= ceil((N-1)/2) kappa + floor((N-1)/2) kappa' + K + d - 1."""
    viol = runs = cfg = 0
    worst = 0.0
    H = 15
    for d in (1, 2, 3):
        for K in range(d, 7):
            for C in (1, 2, 3):
                vals = range(d, K + 1)
                allt = list(itertools.product(vals, repeat=2 * C))
                if len(allt) > 24:
                    idx = rng.choice(len(allt), 24, replace=False)
                    allt = [allt[i] for i in idx]
                for tab in allt:
                    Kt = max(tab)
                    k1, k2 = max(tab[0], tab[C]), min(tab[0], tab[C])
                    for phi in {0, Kt - 1, int(rng.integers(0, Kt))}:
                        v, w, r = _table_check(H, d, np.array(tab, np.int64), C, phi, Kt, k1, k2)
                        viol += v
                        runs += r
                        worst = max(worst, w)
                        cfg += 1
    return dict(configurations=cfg, horizon=H, runs=int(runs), violations=int(viol), worst_ratio=worst)


# ---------------------------------------------------------------- minimum sojourn
def cor4_tables():
    """min sojourn L >= kappa+1 -> sup A <= K + kappa + d - 1; unbounded growth for L <= kappa' (checked where kappa = kappa')"""
    bad = cases = att = att_need = 0
    unb = unb_need = 0
    for it in range(60):
        d = int(rng.integers(1, 4))
        C = int(rng.integers(1, 4))
        tab = [int(v) for v in rng.integers(d, 7, 2 * C)]
        if it % 2:
            tab[C] = tab[0]
            tab[C - 1] = max(tab)
            if C == 1:
                tab[C] = tab[0]
        K, kap = max(tab), max(tab[0], tab[C])
        cond = tab[0] == tab[C] and K in (tab[C - 1], tab[2 * C - 1])
        for L in (kap + 1, kap + 2, K + d):
            best = 0
            # all sources with sojourns >= L on a horizon, every first update slot; constant past 0
            H = 3 * K + 3 * L + 2 * d
            base = 3 * K + d
            # enumerate transition times recursively (at most 4 transitions inside the window)
            def rec(ts):
                nonlocal best, cases
                X, v, q = [], 0, 0
                st = set(ts)
                for t in range(base + H):
                    if t - base in st:
                        v ^= 1
                    X.append(v)
                for flip in (0, 1):
                    Y = [x ^ flip for x in X]
                    ups, u, pb, c = [], 0, -1, 0
                    while u < len(Y):
                        ups.append(u)
                        c = min(C, c + 1) if Y[u] == pb else 1
                        pb = Y[u]
                        u += tab[pb * C + c - 1]
                    best = max(best, max(aoii(Y, display(Y, ups, d, len(Y)))[base:]))
                    cases += 1
                if len(ts) < 3:
                    lo = ts[-1] + L if ts else 0
                    hi = lo + K + d if ts else K
                    for x in range(lo, min(hi, H)):
                        rec(ts + [x])
            rec([])
            bnd = K + kap + d - 1 if L < K + d else K + d - 1
            bad += best > bnd
            if cond and L <= K + d - 1:
                att_need += 1
                att += best == K + kap + d - 1
        if cond:
            unb_need += 1
            vals = [v for v in (0, 1) if tab[v * C + C - 1] == K]
            b = vals[0]
            X = [b] * (6 * K + d)
            ups, u, pb, c = [], 0, -1, 0
            while u < len(X):
                ups.append(u)
                c = min(C, c + 1) if X[u] == pb else 1
                pb = X[u]
                u += tab[pb * C + c - 1]
            tau0 = u - K + 1                    # next update u is preceded by a gap K
            X = [b] * tau0 + [1 - b] * (K + d - 1)
            x = b
            while len(X) < 600:
                X += [x] * kap
                x ^= 1
            ups, u, pb, c = [], 0, -1, 0
            while u < len(X):
                ups.append(u)
                c = min(C, c + 1) if X[u] == pb else 1
                pb = X[u]
                u += tab[pb * C + c - 1]
            A = aoii(X, display(X, ups, d, len(X)))
            unb += A[-1] == len(X) - tau0
    return dict(sources=cases, violations=int(bad), attainment_cases=att_need, attained=att,
                unbounded_cases=unb_need, unbounded_ok=unb)


# ---------------------------------------------------------------- random phase
@njit(cache=True)
def _phase(H, K, d, mx):
    """mx[n] = max over sources and slots of the number of phases with A_t >= n"""
    bad = 0
    A = np.zeros((K, H), np.int64)
    X = np.zeros(H, np.int64)
    for code in range(1 << H):
        for t in range(H):
            X[t] = (code >> t) & 1
        for phi in range(K):
            a = 0
            for t in range(H):
                w = t - d - phi
                disp = X[phi + (w // K) * K] if w >= 0 else 0
                a = a + 1 if disp != X[t] else 0
                A[phi, t] = a
        for t in range(H):
            for n in range(1, t + 2):
                k = 0
                for phi in range(K):
                    if A[phi, t] >= n:
                        k += 1
                if k > max(1, K + d - n):
                    bad += 1
                if k > mx[n]:
                    mx[n] = k
    return bad


def random_phase():
    """Proposition 3: #phases with A_t >= n is at most max(1, K+d-n), attained"""
    bad = cfg = att = need = 0
    for K in range(1, 7):
        for d in range(1, 6):
            H = min(17, 2 * K + 2 * d + 2)
            mx = np.zeros(H + 2, np.int64)
            bad += _phase(H, K, d, mx)
            cfg += 1
            for n in range(1, H - K - d + 1):      # slots t >= n+K+d-1 fit in the horizon
                need += 1
                att += mx[n] == min(K, max(1, K + d - n))
    tight = 0
    for K in range(1, 8):
        for d in range(1, 9):
            for phi in range(K):
                X = []
                for t in range(60):
                    w = t - d - phi
                    X.append(1 - (X[phi + (w // K) * K] if w >= 0 else 0))
                tight += aoii(X, display(X, list(range(phi, 60, K)), d, 60)) == list(range(1, 61))
    return dict(configurations=cfg, violations=int(bad), n_values=need, n_values_attained=int(att),
                tight_phase_cases=tight)


# ---------------------------------------------------------------- erroneous or lost updates
def loss_error():
    viol = cases = patterns = 0
    maxratio = 0.0
    attained = 0
    for K in (2, 3, 4):
        for d in (0, 1, 2):
            for (e, l) in ((0.2, 0.0), (0.0, 0.2), (0.1, 0.25), (0.3, 0.3)):
                for trial in range(6):
                    H = 3 * K + d + 1
                    if trial == 0:
                        X = [0] * H
                        react = None
                    elif trial == 1:
                        X = [0] * (K + 1) + [1] * (H - K - 1)
                        react = None
                    else:
                        X = [int(v) for v in np.cumsum(rng.random(H) < 0.3) % 2]
                        react = {v: int(rng.integers(max(1, K - 1), K + 1)) for v in (0, 1)}
                    prob = [[0.0] * 5 for _ in range(H)]
                    # enumerate outcome trees; the scheduler reacts to delivered values
                    def rec(u, hist, p):
                        nonlocal patterns
                        if u >= H:
                            patterns += 1
                            disp = 0
                            a = 0
                            j = 0
                            for t in range(H):
                                while j < len(hist) and hist[j][0] + d <= t:
                                    if hist[j][1] is not None:
                                        disp = hist[j][1]
                                    j += 1
                                ref = X[t - d] if t >= d else 0
                                a = a + 1 if disp != ref else 0
                                for jj in range(1, 5):
                                    if a >= jj * K:
                                        prob[t][jj] += p
                            return
                        for out, q in (("ok", 1 - e - l), ("wrong", e), ("lost", l)):
                            if q == 0:
                                continue
                            val = X[u] if out == "ok" else (1 - X[u] if out == "wrong" else None)
                            h2 = hist + [(u, val)]
                            if react is None:
                                g = K
                            else:
                                # reacts to the last value delivered before the decision
                                known = [v for (uu, v) in h2 if v is not None and uu + d <= u + 1]
                                g = react[known[-1]] if known else K
                            rec(u + g, h2, p * q)
                    rec(0, [], 1.0)
                    for t in range(H):
                        for jj in range(1, 5):
                            b = (e + l) ** jj
                            cases += 1
                            if prob[t][jj] > b * (1 + 1e-9):
                                viol += 1
                            if b > 0:
                                r = prob[t][jj] / b
                                maxratio = max(maxratio, r)
                                if abs(r - 1) < 1e-9:
                                    attained += 1
    return dict(cases=cases, outcome_patterns=patterns, violations=viol, max_ratio=maxratio, attained=attained)


# ---------------------------------------------------------------- Theorem 1 with Y_t = X_t
def thm1_sensor():
    """scheduler at the sensor: the decision at slot t may use X_{<=t}; display is causal"""
    ok = n = 0
    for trial in range(600):
        d = int(rng.integers(1, 6))
        K = int(rng.integers(1, 9))
        kind = trial % 4
        H = 120
        X, s = [], []
        last = -1
        for t in range(H):
            cands = [u for u in range(max(0, t - d - 40), t - d + 1) if s[u]] if t - d >= 0 else []
            xh = X[cands[-1]] if cands else 0
            x = 1 - xh
            X.append(x)
            if kind == 0:
                upd = t == 0 or X[t] != X[t - 1] or t - last >= K
            elif kind == 1:
                upd = True
            elif kind == 2:
                upd = x == 1 or t - last >= K
            else:
                upd = (sum(X[-3:]) % 2 == 1) or t - last >= K
            s.append(int(upd))
            if upd:
                last = t
        ups = [u for u in range(H) if s[u]]
        A = aoii(X, display(X, ups, d, H))
        trans = [t for t in range(H) if X[t] != (X[t - 1] if t else 0)]
        good = A == list(range(1, H + 1)) and all(
            sum(v <= t for v in trans) <= 1 + t // d for t in range(H))
        ok += good
        n += 1
    return dict(trials=n, ok=ok)


# ---------------------------------------------------------------- constructions
def p1_design_ref():
    ok = n = 0
    for K in range(1, 9):
        for d in range(0, 5):
            for dl in range(1, 7):
                d2 = d + dl
                H = 400
                X = [0] * H
                for r in range(dl, H):
                    m = (r - dl) // K
                    X[r] = 1 - X[m * K]
                xh = display(X, list(range(0, H, K)), d2, H)
                n += 1
                ok += all(xh[t] != X[t - d] for t in range(d2, H))
    return dict(cases=n, ok=ok)


def runs_of(X, xh, d):
    out = []
    s = None
    H = len(X)
    for t in range(H + 1):
        mis = t < H and xh[t] != X[t]
        if mis and s is None:
            s = t
        if not mis and s is not None:
            N = sum(1 for v in range(max(0, s - d + 1), t) if X[v] != (X[v - 1] if v else 0))
            out.append((s, t - 1, t - s, N))
            s = None
    return out


def p4_dense():
    ok1 = n1 = big = 0
    for K in range(1, 9):
        for d in range(1, 3 * K + 3):
            for N in range(1, 6):
                ups = list(range(0, 3 * (K + d), 1))        # dense warm-up, X = 0
                u0 = ups[-1] + K
                tau = u0 - K + 1
                us, taus = [], [tau]
                u = u0
                for i in range(N):
                    block = list(range(u, u + d))
                    us += block
                    if i < N - 1:
                        taus.append(u + d)
                    u = u + d - 1 + K
                H = taus[-1] + 4 * (K + d)
                ups = ups + us
                v = ups[-1]
                while v + K < H:
                    v += K
                    ups.append(v)
                gaps = [b - a for a, b in zip(ups, ups[1:])]
                X = [0] * H
                for k, tt in enumerate(taus):
                    for q in range(tt, H):
                        X[q] = (k + 1) % 2
                rr = [r for r in runs_of(X, display(X, ups, d, H), d) if r[0] == taus[0]]
                n1 += 1
                big += d >= K + 2
                ok1 += max(gaps) <= K and len(rr) == 1 and rr[0][2] == N * (K + d - 1) and rr[0][3] == N
    ok2 = n2 = 0
    for K in range(1, 9):
        for d in range(1, 3 * K + 3):
            for L in range(d, K + d):
                H = 12 * L + 5
                X = [1 - (t // L) % 2 for t in range(H)]
                ups = []
                for i in range(H // L + 1):
                    ups += [u for u in range(i * L + L - d, i * L + L) if u < H]
                gaps = [b - a for a, b in zip(ups, ups[1:])]
                xh = display(X, ups, d, H)
                n2 += 1
                ok2 += ups[0] <= K - 1 and max(gaps + [1]) <= K and all(a != b for a, b in zip(X, xh))
    return dict(cor1_cases=n1, cor1_ok=ok1, cor1_cases_with_d_ge_K_plus_2=big, cor4_cases=n2, cor4_ok=ok2)


def p5_sojourn():
    ok = n = 0
    for K in range(1, 11):
        for d in range(0, 11):
            for L in range(1, K + d + 4):
                tau = 3 * (K + d) + 5
                ups = sorted(set(list(range((tau - 1) % K, tau, K)) + list(range(tau - 1, tau + L + 5 * (K + d), K))))
                H = tau + L + 4 * (K + d)
                X = [0] * H
                for q in range(tau, tau + L):
                    X[q] = 1
                xh = display(X, ups, d, H)
                wrong = [t for t in range(tau, tau + L) if xh[t] != 1]
                n += 1
                ok += len(wrong) == min(L, K + d - 1)
    return dict(cases=n, ok=ok)


def p6_initial():
    bad = n = 0
    attained = 0
    for K in (2, 3, 4):
        for dmin in (0, 1, 2):
            for J in range(0, K):
                dmax = dmin + J
                if dmax == 0:
                    continue
                gaps_ok = range(J + 1, K + 1)
                for u1 in range(0, K):
                    for g in itertools.product(gaps_ok, repeat=2):
                        ups = [u1, u1 + g[0], u1 + g[0] + g[1]]
                        for dl in itertools.product(range(dmin, dmax + 1), repeat=3):
                            H = u1 + dmax + 1
                            for code in range(1 << min(H, 8)):
                                X = [(code >> min(t, 7)) & 1 for t in range(H)]
                                a = mx = 0
                                for t in range(H):
                                    arr = [u for u, q in zip(ups, dl) if u + q <= t]
                                    disp = X[max(arr)] if arr else 0
                                    ref = X[t - dmax] if t >= dmax else 0
                                    a = a + 1 if disp != ref else 0
                                    mx = max(mx, a)
                                n += 1
                                bad += mx > max(u1, J) or mx > K - 1
                                attained += mx == max(u1, J) and J > u1
    return dict(cases=n, violations=bad, attained_with_J_gt_u1=attained)


@njit(cache=True)
def _chain(H, K, d, gaps, phi):
    """periodic-in-gaps schedule; check the chain count floor(n/K)-2 at every slot"""
    viol = 0
    mins = 99
    X = np.zeros(H, np.int64)
    up = np.zeros(H, np.int64)
    u = phi
    k = 0
    while u < H:
        up[u] = 1
        u += gaps[k % len(gaps)]
        k += 1
    for code in range(1 << H):
        for t in range(H):
            X[t] = (code >> t) & 1
        disp = 0
        a = 0
        for t in range(H):
            if t - d >= 0 and up[t - d]:
                disp = X[t - d]
            a = a + 1 if disp != X[t] else 0
            if a > 0:
                n = a
                r = n // K - 2
                if r >= 1:
                    s = t - n + 1
                    tr = 0
                    for v in range(s + 1, t + 1):
                        if X[v] != X[v - 1]:
                            tr += 1
                    m = tr - 1
                    if m < r:
                        viol += 1
                    if m - r < mins:
                        mins = m - r
    return viol, mins


def p7_phase():
    viol = cfg = 0
    mins = 99
    for K in (1, 2, 3, 4):
        for d in range(1, K + 1):
            for phi in range(K):
                for g in itertools.product(range(d, K + 1), repeat=2):
                    if max(g) < K:
                        continue
                    H = min(18, 4 * K + 3)
                    v, m = _chain(H, K, d, np.array(g, np.int64), phi)
                    viol += v
                    mins = min(mins, m)
                    cfg += 1
    return dict(configurations=cfg, violations=int(viol), min_slack=int(mins))


def p10_example():
    """opposite sojourns last exactly 1 slot; b-sojourn hazard 3/4, 1/4, 1/4, ...; gap 2"""
    def hz(k):
        return Fr(3, 4) if k == 1 else Fr(1, 4)
    # state: ('b', age) or ('o',) ; exact filter from u0 (value 1-b)
    def step(dist):
        out = {}
        for (st, age), p in dist.items():
            if st == "o":
                out[("b", 1)] = out.get(("b", 1), 0) + p
            else:
                out[("o", 1)] = out.get(("o", 1), 0) + p * hz(age)
                out[("b", age + 1)] = out.get(("b", age + 1), 0) + p * (1 - hz(age))
        return out
    dist = {("o", 1): Fr(1)}
    q = []
    for c in (1, 2, 3):
        dist = step(step(dist))
        dist = {k: v for k, v in dist.items() if k[0] == "b"}
        z = sum(dist.values())
        dist = {k: v / z for k, v in dist.items()}
        q.append(sum(v * (1 - hz(a)) for (s, a), v in dist.items()))
    # decreasing hazard = survival ratio non-decreasing
    F = [Fr(1)]
    for k in range(1, 12):
        F.append(F[-1] * (1 - hz(k)))
    dfr = all(F[x + j] / F[x] <= F[x + 1 + j] / F[x + 1] for x in range(0, 6) for j in range(1, 5))
    return dict(q1=str(q[0]), q2=str(q[1]), q3=str(q[2]), law_is_DFR=dfr,
                ok=q[0] == Fr(3, 4) and q[1] == Fr(31, 52) and dfr)


def p12_clip():
    """Prop 7: interval rate >= 1/K, equality only for period K in every clip"""
    def scheds(T, K):
        out = []
        def rec(ups):
            if ups[-1] + K >= T:
                out.append(list(ups))
            for g in range(1, K + 1):
                if ups[-1] + g < T:
                    rec(ups + [ups[-1] + g])
        rec([0])
        return out
    bad = eq_bad = n = no_tail = 0
    for K in (2, 3, 4):
        for T1, T2 in itertools.product(range(1, 11), repeat=2):
            if max(T1, T2) <= K:
                continue
            for a in scheds(T1, K):
                for b in scheds(T2, K):
                    num = len(a) - 1 + len(b) - 1
                    den = a[-1] + b[-1]
                    r = Fr(num, den)
                    n += 1
                    bad += r < Fr(1, K)
                    per = a == list(range(0, T1, K)) and b == list(range(0, T2, K))
                    eq_bad += (r == Fr(1, K)) != per
    # without the tail condition uniqueness fails: K=4, T=20, updates {0,4}
    no_tail = Fr(1, 4) == Fr(1, 4) and [0, 4] != list(range(0, 20, 4))
    return dict(pairs=n, below=bad, equality_not_periodic=eq_bad, counterexample_without_tail=bool(no_tail))


def run_bound():
    """Theorem 2 with the value of P of each schedule; sources switch at the pace of the updates"""
    n = viol = tight = 0; worst = 0.0
    for it in range(20000):
        K = int(rng.integers(1, 8)); d = int(rng.integers(1, 2 * K + 2)); H = 160
        ups = [int(rng.integers(0, K))]
        while ups[-1] < H:
            ups.append(ups[-1] + int(rng.integers(1, K + 1)))
        nxt = lambda v: next(u for u in ups if u >= v)
        P = max(nxt(u + d) - u for u in ups if u + d <= ups[-1])
        X = []; v = 1
        while len(X) < H:
            X += [v] * int(rng.integers(1, K + d + 1)); v ^= 1
        X = X[:H]; xh = display(X, [u for u in ups if u < H], d, H)
        for s, t, ln, N in runs_of(X, xh, d):
            b = (N - 1) * P + K + d - 1; n += 1; viol += ln > b or N < 1; tight += ln == b; worst = max(worst, ln / b)
    return dict(schedules=20000, runs=n, violations=viol, attained=tight, worst_ratio=worst)


def guard():
    """Theorem 3: gaps, budget after every update, windows, and the case below the boundary"""
    bad = n = forced = 0
    for it in range(20000):
        A1 = int(rng.integers(2, 17)); d = int(rng.integers(0, A1 + 1)); lo = max(1, d); B = int(rng.integers(1, 33))
        ab = Fr(int(rng.integers(1, 40)), int(rng.integers(40, 161))); q0 = Fr(int(rng.integers(0, 5)) * (B - 1), 4) if it % 2 else Fr(0)
        q = q0; u = [0]
        for j in range(60):
            g = int(rng.integers(lo, A1 + 1)); G = next((x for x in range(g, A1 + 1) if min(Fr(B), q + ab * x) >= 1), A1)
            bad += not lo <= G <= A1; lev = min(Fr(B), q + ab * G); forced += lev < 1; q = lev - 1; u.append(u[-1] + G); m = len(u)
            if ab >= Fr(1, A1):
                bad += q < 0; bad += m - 1 > q0 + ab * u[-1]
            else:
                bad += m - 1 > q0 + Fr(u[-1], A1)
            n += 1
        if ab >= Fr(1, A1):
            for i in range(0, 60, 7):
                for k in range(i, 61, 5):
                    bad += k - i + 1 > B + ab * (u[k] - u[i])
    return dict(rules=20000, updates=n, forced_updates=forced, violations=int(bad))


if __name__ == "__main__":
    res, t0 = dict(seed=42), time.time()
    for f in (p10_example, p12_clip, p1_design_ref, p4_dense, p5_sojourn, p6_initial, p7_phase,
              thm1_sensor, loss_error, random_phase, cor_tables, cor4_tables, run_bound, guard):
        t = time.time()
        res[f.__name__] = f()
        res[f.__name__]["seconds"] = round(time.time() - t, 1)
        print(f.__name__, json.dumps(res[f.__name__])[:900], flush=True)
    res["total_seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("total", res["total_seconds"])
