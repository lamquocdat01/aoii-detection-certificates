#!/usr/bin/env python3
"""Does the gain come from sojourns of one or two slots?  The state is replaced by its majority over 5 slots
(t-2..t+2, clip ends repeated) and the design is repeated.  d = 2, A = 15, seed = 42, main split.
 exact : design on the smoothed design clips, updates return the smoothed state
 raw   : AoII against the smoothed state, but every update returns the detector output of its own frame; once with the
         schedule of the paper (designed on the unsmoothed traces) and once with the design on the smoothed traces
Needs enum_smoothed_d2.npy in AOII_CACHE (written on the first run, 0.3 GB).  Output: results/smoothed.json"""
import json

import numpy as np
from numba import njit

import enumerate_tables as EN
import fasteval as F
import kernels as R
import mixtures as L
import workload as WL

D, A = 2, 15


def smooth(g):
    x = np.pad(g.astype(int), 2, mode="edge"); return (x[:-4] + x[1:-3] + x[2:-2] + x[3:-1] + x[4:] >= 3).astype(np.int8)


@njit(cache=True)
def sim(g, y, tab, C, d):
    """one clip: reference g, update at u returns y[u]; (sumA, updates - 1, last update slot)"""
    T = g.shape[0]; arr = np.full(T + d + 1, -1, np.int64); u = 0; pb = -1; c = 0; n = 0; last = 0
    while u < T:
        n += 1; last = u; arr[u + d] = u; b = y[u]
        c = (c + 1 if c < C else C) if b == pb else 1
        pb = b; u += tab[b * C + c - 1]
    disp = 0; a = 0; s = 0
    for t in range(T):
        if arr[t] >= 0:
            disp = y[arr[t]]
        a = a + 1 if disp != g[t] else 0
        s += a
    return s, n - 1, last


def pc(ps, pr, tab):
    t = np.asarray(tab, np.int64); return np.array([sim(ps.g[s:s + n], pr.g[s:s + n], t, len(t) // 2, D) for s, n in zip(ps.starts, ps.lens)], float).T


def main():
    vids, keys, train, test = R.setup(); sv = {k: dict(g=smooth(v["g"]), S=v["S"]) for k, v in vids.items()}; tr = set(train)
    grp = np.array([0 if k in tr else 1 for k in keys], np.int64); EN.run("enum_smoothed_d2", F.Pack(sv, keys), grp, 2, D, ["train", "test"])
    E = L.Enum(2, "enum_smoothed_d2"); ps, pr = F.Pack(sv, test), F.Pack(vids, test); W = L.boot_W(len(test)); P = json.load(open(F.RESULTS / "design.json", encoding="utf-8"))["designs"]
    assert (pc(pr, pr, (2, 2, 5, 2, 6, 9)) == R.pc(pr, (2, 2, 5, 2, 6, 9), D)).all()
    w = WL.row(sv, keys, "smoothed"); dis = np.concatenate([sv[k]["g"] != vids[k]["g"] for k in keys])
    out = dict(seed=F.SEED, filter="majority of 5 slots", d=D, A=A, workload=w, share_of_slots_changed=float(dis.mean()), rows=[])
    for ab in (0.125, 0.25):
        K = round(1 / ab); ds = E.design(lambda l: l == "train", A, ab); orc = E.design(lambda l: l == "test", A, ab); raw = P[f"d2|train|{A}|{ab}"]
        for nm, x, y in (("exact", ds, ps), ("raw verdicts, design on smoothed", ds, pr), ("raw verdicts, design of the paper", raw, pr)):
            ev = lambda t: pc(ps, y, t)
            o = (1 - x["theta"]) * ev(x["lo"]) + x["theta"] * ev(x["hi"]); pe = ev((K, K)); fam = np.stack([ev((k, k)) for k in range(2, A + 2)])
            r = dict(abar=ab, case=nm, lo=x["lo"], hi=x["hi"], theta=x["theta"], periodic=L.J(pe, ps), history=L.J(o, ps), rate=L.rate(o), vs_periodic=L.compare(o, pe, ps, W), equal_rate=L.vs_family(o, fam, ps, W))
            if nm == "exact":
                q = L.mix_pc(ps, orc); r["oracle"] = L.J(q, ps)
            out["rows"].append(r); print(ab, nm, x["lo"], x["hi"], "per %.4f hist %.4f rate %.4f red %.3f %s eq %.3f %s" % (r["periodic"], r["history"], r["rate"], r["vs_periodic"]["gain"], np.round(r["vs_periodic"]["gain_ci95"], 3), r["equal_rate"]["gain"], np.round(r["equal_rate"]["gain_ci95"], 3)), flush=True)
    print({k: w[k] for k in ("slots", "in_event", "events", "silences")}, out["share_of_slots_changed"])
    L.jdump("smoothed.json", out)


if __name__ == "__main__":
    main()
