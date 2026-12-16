#!/usr/bin/env python3
"""Sojourn lengths of the traces: all event runs, and the silences that are interior to a clip."""
import numpy as np


def sojourns(vids, keys):
    Dl, Gl = [], []
    for k in keys:
        g = vids[k]["g"]
        ch = np.flatnonzero(np.diff(g)) + 1
        b = np.concatenate(([0], ch, [len(g)]))
        for i in range(len(b) - 1):
            L = b[i + 1] - b[i]
            if g[b[i]] == 1:
                Dl.append(L)
            elif 0 < i < len(b) - 2:
                Gl.append(L)
    return np.array(Dl), np.array(Gl)
