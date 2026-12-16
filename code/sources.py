#!/usr/bin/env python3
"""Synthetic two-state sources fitted to the training clips: a Markov chain with the same mean sojourns and a
semi-Markov (alternating renewal) source that resamples the measured sojourn lengths.  seed = 42.
A clip starts with an event with the stationary probability; in that case the first silence is dropped.
`swapped_pack` reproduces the defect of release 1.1.0 (file holdout_delta.py): all labels were flipped when a
clip started in the other state, so that events carried the silence lengths and vice versa."""
import json
import numpy as np
import fasteval as F
import sojourns as B3


def _pack(drawG, drawD, pi1, rng, n_clips, T, n):
    syn = {}
    for i in range(n_clips):
        L = np.empty(2 * n, int); L[0::2] = drawG(n); L[1::2] = drawD(n); lab = np.arange(2 * n) % 2
        s = int(rng.random() < pi1)
        g = np.repeat(lab[s:], L[s:]); assert len(g) >= T
        syn[("syn", "%03d" % i)] = dict(g=g[:T].astype(np.int8))
    return F.Pack(syn, sorted(syn))


def markov_pack(vids, keys, n_clips=40, T=50000, seed=F.SEED + 7):
    D, G = B3.sojourns(vids, keys); mD, mG = D.mean(), G.mean(); rng = np.random.default_rng(seed)
    return _pack(lambda n: rng.geometric(1 / mG, n), lambda n: rng.geometric(1 / mD, n), mD / (mD + mG), rng, n_clips, T, int(2 * T / (mD + mG)) + 200), dict(mean_D=float(mD), mean_G=float(mG))


def semi_markov_pack(vids, keys, n_clips=40, T=50000, seed=F.SEED + 1):
    D, G = B3.sojourns(vids, keys); mD, mG = D.mean(), G.mean(); rng = np.random.default_rng(seed)
    return _pack(lambda n: rng.choice(G, n), lambda n: rng.choice(D, n), mD / (mD + mG), rng, n_clips, T, int(3 * T / (mD + mG)) + 400), dict(mean_D=float(mD), mean_G=float(mG))


def small(pack, L=5000):
    v = {k: dict(g=pack.g[s:s + L]) for k, s in zip(pack.keys, pack.starts)}
    return F.Pack(v, sorted(v))


def moments(p):
    D, G = [], []
    for s, L in zip(p.starts, p.lens):
        g = p.g[s:s + L]; b = np.concatenate(([0], np.flatnonzero(np.diff(g)) + 1, [L]))
        for i in range(1, len(b) - 2):
            (D if g[b[i]] else G).append(b[i + 1] - b[i])
    return dict(mean_D=float(np.mean(D)), mean_G=float(np.mean(G)), median_D=float(np.median(D)), median_G=float(np.median(G)), in_event=float(p.g.mean()), n=len(D))


def swapped_pack(drawG, drawD, rng, n_clips, T, n):
    """defective generator of release 1.1.0, kept only to document the defect"""
    syn = {}
    for i in range(n_clips):
        L = np.empty(2 * n, int); L[0::2] = drawG(n); L[1::2] = drawD(n)
        start = int(rng.integers(0, 2))
        syn[("synth", str(i))] = dict(g=np.repeat((np.arange(2 * n) + start) % 2, L)[:T].astype(np.int8))
    return F.Pack(syn, sorted(syn))


if __name__ == "__main__":
    import kernels as R
    vids, keys, train, test = R.setup(); D, G = B3.sojourns(vids, train); mD, mG = float(D.mean()), float(G.mean())
    rng = np.random.default_rng(F.SEED + 1); n = int(50000 / (mD + mG)) * 2 + 20
    out = dict(target=dict(mean_D=mD, mean_G=mG, in_event=mD / (mD + mG)), markov=moments(markov_pack(vids, train)[0]), semi_markov=moments(semi_markov_pack(vids, train)[0]),
               release_1_1_0_generator=moments(swapped_pack(lambda n: rng.choice(G, n), lambda n: rng.choice(D, n), rng, 40, 50000, n)))
    for k, v in out.items(): print(k, v)
    json.dump(out, open(F.RESULTS / "source_check.json", "w"), indent=1)
