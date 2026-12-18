#!/usr/bin/env python3
"""Check that the rows of every clip are in temporal order -> results/frame_order.json

The error corrected in release 1.2.0 was a column stored in the order that sorting unpadded frame numbers as text
produces (1, 10, 100, ..., 2, 20, ...). For every clip of the three datasets this script applies that permutation
and its inverse to the stored state g_t and compares three orders: as stored, permuted, inverse-permuted.

Criteria (a scrambled order breaks events into pieces and decorrelates g_t from the motion-gate score, which was
always stored in temporal order):
  1. summed over each dataset, the stored order has the fewest state changes;
  2. no clip is better explained by a permutation on both counts, i.e. with fewer state changes AND a higher
     correlation between g_t and the score than the stored order.
Exit code 0 only if both criteria hold."""
import json
import sys
import numpy as np
import pandas as pd
import fasteval as F


def changes(x):
    return int((np.diff(x) != 0).sum())


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")


if __name__ == "__main__":
    d = pd.read_parquet(F.DATA); rows = []
    for (ds, v), c in d.groupby(["dataset", "video"], sort=False):
        assert (np.diff(c.frame.values) == 1).all(), (ds, v)
        g, s = c.g_t.values, c.score.values; n = len(g)
        L = np.array(sorted(range(n), key=lambda i: str(i + 1)))
        orders = dict(stored=g, permuted=g[L], inverse=g[np.argsort(L)])
        rows.append(dict(dataset=ds, video=str(v), frames=n, identity=bool((L == np.arange(n)).all()),
                         changes={k: changes(x) for k, x in orders.items()}, corr_score={k: corr(x, s) for k, x in orders.items()}))
    out = dict(datasets={}, clips=rows)
    for ds in F.DATASETS:
        R = [r for r in rows if r["dataset"] == ds]; tot = {k: sum(r["changes"][k] for r in R) for k in ("stored", "permuted", "inverse")}
        better = [r["video"] for r in R for k in ("permuted", "inverse")
                  if r["changes"][k] < r["changes"]["stored"] and r["corr_score"][k] > r["corr_score"]["stored"]]
        out["datasets"][ds] = dict(clips=len(R), changes=tot, fewest_when_stored=tot["stored"] < min(tot["permuted"], tot["inverse"]), clips_better_permuted=better)
        print(ds, len(R), "clips; state changes stored / permuted / inverse:", tot["stored"], tot["permuted"], tot["inverse"], "; clips better permuted:", better or "none")
    json.dump(out, open(F.RESULTS / "frame_order.json", "w", encoding="utf-8"), indent=1)
    sys.exit(0 if all(x["fewest_when_stored"] and not x["clips_better_permuted"] for x in out["datasets"].values()) else 1)
