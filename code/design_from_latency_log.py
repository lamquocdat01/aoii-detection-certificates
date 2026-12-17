#!/usr/bin/env python3
"""Main table at the delay implied by a per-inference latency log.
CSV: one row per update, columns runtime and ms, or the format of data/latency (runtime, every, latency_ms); conditions
with a different "every" are kept apart.  Prints p50/p99/p99.9/max per runtime and the design delay
d = ceil(p99.9 / slot); then evaluates the held-out main table at that d.
Usage: python design_from_latency_log.py latency.csv [--slot-ms 33.3333] [--min-frames 10000]
If the enumeration at that d is not cached, run first:  python enumerate_tables.py <d>"""
import argparse, json, math
import numpy as np, pandas as pd
import fasteval as F, kernels as R, mixtures as L, design as DD


def table(d):
    vids, keys, train, test = R.setup(); tr, te = F.Pack(vids, train), F.Pack(vids, test); E = L.Enum(d); W = L.boot_W(len(te.lens)); rows = []
    for A, ab in L.CFG5:
        if d > A + 1:
            continue
        x = E.design(DD.IS["train"], A, ab)
        if x is None:
            rows.append(dict(d=d, A=A, abar=ab, infeasible=True)); continue
        K = max(d, round(1 / ab)); per = R.pc(te, (K, K), d).astype(float); o = L.mix_pc(te, x); g = L.guard_pc(te, L.guard_design(tr, x, A, ab, d))
        rows.append(dict(d=d, A=A, abar=ab, design=x, periodic=L.J(per, te), history=L.J(o, te), rate=L.rate(o), vs_periodic=L.compare(o, per, te, W), guarded=L.J(g, te), guarded_vs_periodic=L.compare(g, per, te, W)))
        print(f"d={d} A={A} abar={ab}: periodic {L.J(per, te):.4f} history {L.J(o, te):.4f} gain {rows[-1]['vs_periodic']['gain']:.3f} guarded {L.J(g, te):.4f}")
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--slot-ms", type=float, default=1000 / 30); ap.add_argument("--min-frames", type=int, default=10000); ap.add_argument("--out", default="latency_log.json")
    a = ap.parse_args(); df = pd.read_csv(a.csv).rename(columns=dict(latency_ms="ms")); assert {"runtime", "ms"} <= set(df.columns), "need columns runtime, ms"
    if "every" in df.columns:
        df["runtime"] = df.runtime + " every " + df.every.astype(str)
    out = dict(source=a.csv, slot_ms=a.slot_ms, runtimes={}, tables={})
    for rt, x in df.groupby("runtime"):
        ms = x.ms.to_numpy(float); assert np.isfinite(ms).all() and (ms > 0).all()
        q = {k: float(np.percentile(ms, p)) for k, p in (("p50", 50), ("p99", 99), ("p99.9", 99.9))}; d = math.ceil(q["p99.9"] / a.slot_ms - 1e-9)
        out["runtimes"][str(rt)] = dict(frames=len(ms), mean=float(ms.mean()), **q, max=float(ms.max()), d=d, d_max=math.ceil(ms.max() / a.slot_ms - 1e-9), frac_exceeding_d=float((ms > d * a.slot_ms).mean()), enough_frames=len(ms) >= a.min_frames)
        print(rt, out["runtimes"][str(rt)])
        if len(ms) < a.min_frames:
            print(f"  WARNING: {len(ms)} frames < {a.min_frames}; p99.9 is unreliable")
    for d in sorted({v["d"] for v in out["runtimes"].values()}):
        if not (R.CACHE / f"enum_corpus_d{d}.json").exists():
            print(f"enumeration at d={d} is missing: run  python enumerate_tables.py {d}"); continue
        out["tables"][str(d)] = table(d)
    L.jdump(a.out, out)


if __name__ == "__main__":
    main()
