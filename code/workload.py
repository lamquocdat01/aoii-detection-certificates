#!/usr/bin/env python3
"""Workload table, sojourn statistics and the board-power model.  seed = 42.
Outputs: results/workload.json, results/power.json"""
import json
import numpy as np
import pandas as pd
import fasteval as F
import kernels as R
import sojourns as SJ

DOI = dict(CDnet2014="10.1109/CVPRW.2014.126", LASIESTA="10.1016/j.cviu.2016.08.005", BMC="10.1007/978-3-642-37410-4_25")


def law(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), cv=float(x.std() / x.mean()), single=float((x == 1).mean()), le4=float((x <= 4).mean()), min=int(x.min()), max=int(x.max()))


def row(vids, ks, name):
    D, G = SJ.sojourns(vids, ks); g = np.concatenate([vids[k]["g"] for k in ks])
    return dict(name=name, videos=len(ks), slots=int(len(g)), in_event=float(g.mean()), events=law(D), silences=law(G))


def workload():
    vids, keys, train, test = R.setup(); tr = set(train)
    sparse = [k for k in keys if vids[k]["g"].mean() < 0.3]
    out = dict(rows=[dict(row(vids, [k for k in keys if k[0] == ds], ds), doi=DOI[ds]) for ds in F.DATASETS], total=row(vids, keys, "Total"),
               sparse=row(vids, sparse, "Sparse"), train=row(vids, train, "train"), test=row(vids, test, "test"),
               split={ds: [sum(k[0] == ds for k in train), sum(k[0] == ds for k in test)] for ds in F.DATASETS},
               sparse_in_train=sum(k in tr for k in sparse), clip_length=[int(min(len(vids[k]["g"]) for k in keys)), int(np.median([len(vids[k]["g"]) for k in keys])), int(max(len(vids[k]["g"]) for k in keys))])
    D, G = SJ.sojourns(vids, keys)
    out["ccdf"] = {nm: dict(x=(xs := np.unique(np.round(np.geomspace(1, 2000, 60)).astype(int))).tolist(), y=[float((z >= v).mean()) for v in xs], mean=float(z.mean())) for nm, z in (("events", D), ("silences", G))}
    json.dump(out, open(F.RESULTS / "workload.json", "w", encoding="utf-8"), indent=1)
    for r in out["rows"] + [out["total"], out["sparse"], out["train"], out["test"]]:
        print(r["name"], r["videos"], r["slots"], round(r["in_event"], 3), r["events"], r["silences"])


def power():
    """affine model P(a) = W0 + s a from the board-power logs: idle (n = 3) and three duty-cycle points (n = 1).
    The logs were taken with YOLO26s, the detection variant, and not with the YOLO26s-seg model that gives g_t."""
    P = F.DATA.parent / "power"
    m = lambda tag, runs: float(np.mean([pd.read_csv(P / f"{tag}_run{r}.csv").query("phase == 'measure'").watt.mean() for r in runs]))
    a = np.array([0, 0.1, 0.2, 0.5]); w = np.array([m("idle_yolo26s", (1, 2, 3))] + [m(f"sweep_yolo26s_k{k}", (1,)) for k in (10, 5, 2)])
    s, w0 = np.polyfit(a, w, 1); r2 = 1 - ((w - w0 - s * a) ** 2).sum() / ((w - w.mean()) ** 2).sum()
    c = pd.read_csv(P / "orin_results.csv"); lat = {k: float(1000 / c[c.tag == t].infer_fps.mean()) for k, t in (("ort", "active_yolo26s"), ("trt", "active_trt_yolo26s"))}
    run = {k: [float(1000 / v) for v in c[c.tag == t].infer_fps] for k, t in (("ort", "active_yolo26s"), ("trt", "active_trt_yolo26s"))}
    out = dict(W0=float(w0), slope=float(s), r2=float(r2), slot_ms=1000 / 30, mean_latency_ms=lat, run_mean_latency_ms=run, d={k: int(np.ceil(v / (1000 / 30))) for k, v in lat.items()},
               detector="YOLO26s (detection variant)",
               note="not the detector of g_t (YOLO26s-seg); mean latency over a 300 s run on one clip (inverse inference throughput), decoding of the image included; latencies of single updates of YOLO26s-seg are in latency.json")
    json.dump(out, open(F.RESULTS / "power.json", "w", encoding="utf-8"), indent=1); print(out)


if __name__ == "__main__":
    workload(); power()
