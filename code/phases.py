#!/usr/bin/env python3
"""Role of the phase of periodic sampling: mean AoII per phase (training and held-out clips), and the tail
Pr[A_t >= n] averaged over the phases against Proposition 3.  d = 2, seed = 42.  Output: results/phases.json"""
import numpy as np
import fasteval as F
import kernels as R
import mixtures as L
import slotsim as S

D = 2


def main():
    vids, keys, train, test = R.setup(); tr, te, full = (F.Pack(vids, k) for k in (train, test, keys)); out = dict(rows=[], tail=[])
    for K in (2, 4, 8):
        a = [float(S.run(tr, [K, K], 1, dmin=D, first_gap=p)[0].mean()) for p in range(K)]
        b = [float(S.run(te, [K, K], 1, dmin=D, first_gap=p)[0].mean()) for p in range(K)]
        i = int(np.argmin(a)); out["rows"].append(dict(K=K, train=a, test=b, best_on_train=i, test_at_best_on_train=b[i], test_phase0=b[0], test_mean=float(np.mean(b)), test_min=min(b), test_max=max(b)))
        print("phase", K, {k: v for k, v in out["rows"][-1].items() if k not in ("train", "test")})
        # tail with the update grid itself shifted (no update at slot 0), as in Proposition 3
        ns = list(range(1, 41)); cnt = np.zeros(len(ns)); worst = np.zeros(len(ns))
        for s0, n in zip(full.starts, full.lens):
            g = full.g[s0:s0 + n]; c = np.zeros((len(ns), n), int)
            for p in range(K):
                t = np.arange(n); w = t - D - p; xh = np.where(w >= 0, g[np.maximum(p + (w // K) * K, 0)], 0); m = xh != g
                q = np.cumsum(m); A = (q - np.maximum.accumulate(np.where(~m, q, 0))) * m
                for j, v in enumerate(ns):
                    c[j] += A >= v
            cnt += c.sum(1); worst = np.maximum(worst, c.max(1))
        out["tail"].append(dict(K=K, n=ns, mean=(cnt / full.T / K).tolist(), largest_fraction_of_phases_at_a_slot=(worst / K).tolist(), bound=[min(1, max(1, K + D - v) / K) for v in ns]))
        x = out["tail"][-1]; assert all(u <= v + 1e-12 for u, v in zip(x["largest_fraction_of_phases_at_a_slot"], x["bound"])); print("tail at K+d:", x["mean"][K + D - 1], "bound", x["bound"][K + D - 1])
    L.jdump("phases.json", out)


main()
