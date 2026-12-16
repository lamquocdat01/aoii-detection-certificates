#!/usr/bin/env python3
"""Where does a gain at the feasibility boundary (A=7, abar=0.125) come from?  d = 2, seed = 42.
Output: results/boundary.json"""
import json
import numpy as np
import fasteval as F
import kernels as R

D, A, AB = 2, 7, 0.125
K = A + 1


def main():
    vids, keys, train, test = R.setup()
    packs = dict(full=F.Pack(vids, keys), train=F.Pack(vids, train), test=F.Pack(vids, test))
    vals = np.arange(2, K + 1)
    tabs = np.array(np.meshgrid(*[vals] * 6, indexing="ij")).reshape(6, -1).T
    out = dict(seed=F.SEED, d=D, A=A, abar=AB, n_tables=len(tabs), sets={}, best_by_convention={}, anatomy={})
    sums = {}
    for s, p in packs.items():
        o = R.tabs_sums(p, tabs, D); sums[s] = o
        M = len(p.lens); cmin = int(sum(-(-L // K) for L in p.lens))
        per = o[-1]
        assert tuple(tabs[-1]) == (8,) * 6 and per[1] + M == cmin
        out["sets"][s] = dict(clips=M, slots=p.T, min_updates_any_capped=cmin, min_rate_P1=cmin / p.T,
                              periodic8=dict(J=per[0] / p.T, P1=(per[1] + M) / p.T, P2=per[1] / p.T, P3=per[1] / per[2]),
                              extra_updates_allowed=dict(old=0.127 * p.T - cmin, P1=0.125 * p.T - cmin,
                                                         P2=0.125 * p.T - (cmin - M)),
                              shortest_clip=int(p.lens.min()))
    for s, p in packs.items():
        o = sums[s]; M = len(p.lens); rows = {}
        for conv in ("old", "P1", "P2", "P3"):
            c = R.slack(o[:, 1], o[:, 2], p.T, M, AB, conv)
            m = R.best_mix(o[:, 0], c); i = R.best_det(o[:, 0], c)
            if m is None:
                rows[conv] = dict(feasible_tables=0); continue
            jper = o[-1, 0] / p.T
            rows[conv] = dict(feasible_tables=int((c <= 1e-9).sum()), det_table=tabs[i].tolist(), det_J=o[i, 0] / p.T,
                              det_gain=1 - o[i, 0] / p.T / jper, mix=[tabs[m[1]].tolist(), tabs[m[2]].tolist()], theta=m[3],
                              mix_J=m[0] / p.T, mix_gain=1 - m[0] / p.T / jper,
                              rates=dict(P1=(o[i, 1] + M) / p.T, P2=o[i, 1] / p.T, P3=o[i, 1] / o[i, 2]))
        out["best_by_convention"][s] = rows
        print(s, json.dumps(out["sets"][s], default=float)); [print("  ", k, v) for k, v in rows.items()]
    # two tables that win only under the tolerance of release 1.1.0
    for name, t in (("corpus_opt", (5, 8, 8, 8, 8, 8)), ("train_opt", (6, 7, 8, 8, 8, 8))):
        an = {}
        for s, p in packs.items():
            x, y = R.pc(p, t, D), R.pc(p, (8,) * 6, D)
            gain = (y[0] - x[0]).astype(float); extra = x[1] - y[1]
            gaps = np.concatenate([np.diff(R.sched_guard(p.g[a:a + L], np.array(t), 3, 8, 1, 1, 10 ** 9, 10 ** 8)) for a, L in zip(p.starts, p.lens)])
            idx = np.argsort(-np.abs(gain))
            # phase control: periodic 8 with every phase, same clips
            an[s] = dict(table=t, rates=dict(P1=(x[1].sum() + len(p.lens)) / p.T, P2=x[1].sum() / p.T, P3=x[1].sum() / x[2].sum()),
                         J=x[0].sum() / p.T, J_per8=y[0].sum() / p.T, extra_updates=int(extra.sum()),
                         area_saved=float(gain.sum()), clips_better=int((gain > 0).sum()), clips_worse=int((gain < 0).sum()),
                         top5=[dict(clip="/".join(p.keys[i]), area_saved=float(gain[i]), extra=int(extra[i])) for i in idx[:5]],
                         share_top1=float(gain[idx[0]] / gain.sum()), max_gap=int(gaps.max()),
                         gap_hist={int(v): int(n) for v, n in zip(*np.unique(gaps, return_counts=True))})
            print(name, s, json.dumps(an[s], default=float))
        out["anatomy"][name] = an
    # phase control: spread of periodic 8 over its 8 phases (first gap phi)
    import slotsim as ST
    for s, p in packs.items():
        J = [float(ST.run(p, [8, 8], 1, dmin=D, first_gap=f)[0].mean()) for f in range(8)]
        out["anatomy"].setdefault("periodic8_phase_J", {})[s] = J
        print("phase", s, np.round(J, 4))
    json.dump(out, open(F.RESULTS / "boundary.json", "w", encoding="utf-8"), indent=1, default=float)


main()
