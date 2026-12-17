#!/usr/bin/env python3
"""Latency of single updates on the embedded board -> results/latency.json
Input: data/latency/orin_latency_per_update.csv, one row per update (columns in the README).
For every condition (runtime, one update every K frames): mean, quantiles and maximum of latency_ms (result available minus
frame ready) and service_ms (the same without waiting for a late previous update), in milliseconds and as a delay
d = ceil(latency / slot), and the shares of updates with d <= 2, 3, 4.  Conditions are never pooled."""
import json
import math
import sys
import numpy as np
import pandas as pd
import fasteval as F

SLOT = 1000 / 30
NAME = dict(trt="TensorRT", ort="ONNX Runtime")


def slots(ms):
    return np.ceil(np.asarray(ms, float) / SLOT - 1e-9).astype(int)


def stats(ms):
    ms = np.asarray(ms, float); d = slots(ms); assert np.isfinite(ms).all() and (ms > 0).all()
    q = dict(p50=50, p95=95, p99=99, p999=99.9); out = dict(n=int(len(ms)), mean=float(ms.mean()), **{k: float(np.percentile(ms, p)) for k, p in q.items()}, max=float(ms.max()))
    out["d"] = {k: int(slots([out[k]])[0]) for k in (*q, "max")}
    out["share_d_le"] = {str(k): float((d <= k).mean()) for k in (1, 2, 3, 4)}; out["count_d"] = {str(k): int(c) for k, c in zip(*np.unique(d, return_counts=True))}
    return out


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else F.DATA.parent / "latency" / "orin_latency_per_update.csv"; c = pd.read_csv(csv); rows = []
    for (rt, k), x in c.groupby(["runtime", "every"], sort=False):
        assert (np.diff(x.frame_idx) == 1).all() and x.frame_idx.iloc[0] == 0, "updates missing"
        rows.append(dict(runtime=rt, name=NAME[rt], every=int(k), rate=1 / int(k), latency_ms=stats(x.latency_ms), service_ms=stats(x.service_ms), waited=int((x.latency_ms - x.service_ms > 1).sum()), clip_medians={a: float(b) for a, b in x.groupby("clip").latency_ms.median().items()}))
    json.dump(dict(slot_ms=SLOT, detector="YOLO26s-seg, input 640 px, confidence 0.25", decoding_included=False, rows=rows), open(F.RESULTS / "latency.json", "w", encoding="utf-8"), indent=1)
    for r in rows:
        a = r["latency_ms"]; print(r["name"], "1 /", r["every"], "n", a["n"], *(f"{k} {a[k]:.1f}" for k in ("p50", "p95", "p99", "p999", "max")), "service max %.1f" % r["service_ms"]["max"], "d", a["d"], a["share_d_le"], a["count_d"], "waited", r["waited"])
