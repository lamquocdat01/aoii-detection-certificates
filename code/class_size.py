#!/usr/bin/env python3
"""Effect of the history depth C on the enumerated design: C = 1, 2, 3 designed on the training clips, replayed on
the held-out clips.  Nothing is selected from this table.  d = 2, seed = 42.  Output: results/class_size.json"""
import numpy as np
import fasteval as F
import kernels as R
import mixtures as L
import design as DD


def main():
    vids, keys, train, test = R.setup(); te = F.Pack(vids, test); W = L.boot_W(len(te.lens)); E = L.Enum(2); dig = E.dig
    cls = {1: (dig[0] == dig[1]) & (dig[1] == dig[2]) & (dig[3] == dig[4]) & (dig[4] == dig[5]), 2: (dig[1] == dig[2]) & (dig[4] == dig[5]), 3: np.ones(E.M, bool)}
    o, T, n = E.sums(DD.IS["train"]); out = dict(seed=F.SEED, d=2, rows=[])
    for A, ab in L.CFG5:
        K = round(1 / ab); per = R.pc(te, (K, K), 2).astype(float); fam = L.per_family(te, A, 2)
        for C in (1, 2, 3):
            ok = np.flatnonzero(cls[C] & (E.mx <= A + 1)); S, c = o[ok, 0], R.slack(o[ok, 1], o[ok, 2], T, n, ab); m = R.best_mix(S, c)
            tie = lambda i: min(np.flatnonzero((S == S[i]) & (np.abs(c - c[i]) < 1e-9)), key=lambda k: (o[ok[k], 1] / max(o[ok[k], 2], 1), R.eff_C(dig[:, ok[k]]), k))
            ds = dict(lo=E.tab(ok[tie(m[1])]), hi=E.tab(ok[tie(m[2])]), theta=m[3], d=2); x = L.mix_pc(te, ds)
            out["rows"].append(dict(A=A, abar=ab, C=C, n_tables=int(len(ok)), **ds, train_J=m[0] / T, test_J=L.J(x, te), test_rate=L.rate(x), vs_periodic=L.compare(x, per, te, W), vs_periodic_equal_rate=L.vs_family(x, fam, te, W)))
            r = out["rows"][-1]; print(A, ab, C, r["n_tables"], r["lo"], r["hi"], "train %.4f test %.4f rate %.4f gain %.3f" % (r["train_J"], r["test_J"], r["test_rate"], r["vs_periodic"]["gain"]), flush=True)
    L.jdump("class_size.json", out)


main()
