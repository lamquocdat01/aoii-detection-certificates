#!/usr/bin/env python3
"""Derive data/events.csv and data/frame_scores.csv from data/frame_scores.parquet.
An event is a maximal run of slots with g_t == 1 inside one clip; onset is the value of `frame`."""
import numpy as np
import pandas as pd
import fasteval as F

f = pd.read_parquet(F.DATA).sort_values(["dataset", "video", "frame"])
f.to_csv(F.DATA.with_suffix(".csv"), index=False, lineterminator="\n")
ev = []
for (ds, v), dd in f.groupby(["dataset", "video"], sort=True):
    g = dd.g_t.to_numpy(); t = dd.frame.to_numpy()
    a = np.flatnonzero((g == 1) & (np.concatenate(([0], g[:-1])) == 0))
    b = np.flatnonzero((g == 1) & (np.concatenate((g[1:], [0])) == 0))
    ev += [(ds, v, i, int(t[x]), int(y - x + 1)) for i, (x, y) in enumerate(zip(a, b))]
e = pd.DataFrame(ev, columns=["dataset", "video", "event_id", "onset", "duration"])
e.to_csv(F.DATA.parent / "events.csv", index=False, lineterminator="\n")
print(e.groupby("dataset").size().to_dict(), len(e))
