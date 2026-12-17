#!/usr/bin/env python3
"""Measure the latency of single updates of the detector on an NVIDIA Jetson board.

Needs the exported detector (YOLO26s-seg, 640 px, end-to-end head) as a TensorRT engine and/or an ONNX file, and video
frames in <frames>/<clip>/input/*.jpg.  Neither is part of the release.
    python3 measure_latency_jetson.py --engine yolo26s-seg_fp16.engine --onnx yolo26s-seg.onnx --frames DIR --out OUT

The camera clock runs at 30 fps and an update takes every K-th frame.  latency_ms = result available minus frame ready, where
the frame is decoded and in memory at its camera tick.  It contains pre-processing, inference with the copies to and from the
GPU, the score threshold and the boxes, and waiting if the previous update is late.  Decoding, masks and transmission are not
included.  Every condition: 10 calls before the clock starts, 500 warm-up updates at the ticks (dropped), 10 000 consecutive
updates.  A condition is dropped if the board is not idle before and after it.
This file has the same detector code and timing loop as the script that produced data/latency; checks that were specific to
our board (other containers on it) are removed."""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import time
import numpy as np

FPS, SIZE, CONF, INIT = 30, 640, 0.25, 10
MAX_GPU, MAX_CPU = 10.0, 30.0


def board_load(seconds):
    """mean GPU and CPU load in per cent, from tegrastats"""
    p = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, text=True); g, c = [], []
    try:
        for _ in range(seconds):
            s = p.stdout.readline(); a, b = re.search(r"GR3D_FREQ (\d+)%", s), re.search(r"CPU \[([^\]]*)\]", s)
            if a and b:
                cores = [int(v) for v in re.findall(r"(\d+)%@", b.group(1))]; g.append(float(a.group(1))); c.append(sum(cores) / max(1, len(cores)))
    finally:
        p.terminate(); p.wait()
    return dict(gpu=sum(g) / max(1, len(g)), cpu=sum(c) / max(1, len(c)), samples=len(g))


def idle(x):
    return x["samples"] > 0 and x["gpu"] <= MAX_GPU and x["cpu"] <= MAX_CPU


def trt_infer(engine):
    import tensorrt as trt
    from cuda import cudart

    def chk(e):
        e = e[0] if isinstance(e, tuple) else e
        if int(e):
            raise RuntimeError("CUDA error %d" % int(e))
    rt = trt.Runtime(trt.Logger(trt.Logger.ERROR)); eng = rt.deserialize_cuda_engine(open(engine, "rb").read()); ctx = eng.create_execution_context()
    err, stream = cudart.cudaStreamCreate(); chk(err); dev, host, outs, inp = {}, {}, [], None
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i); dt = trt.nptype(eng.get_tensor_dtype(n)); sh = tuple(eng.get_tensor_shape(n)); nb = int(np.prod(sh)) * np.dtype(dt).itemsize
        err, ptr = cudart.cudaMalloc(nb); chk(err); dev[n] = (ptr, nb); host[n] = np.zeros(sh, dtype=dt); ctx.set_tensor_address(n, int(ptr))
        if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
            inp = (n, dt)
        else:
            outs.append(n)
    K = cudart.cudaMemcpyKind

    def infer(x, _keep=(rt, eng)):
        x = np.ascontiguousarray(x, dtype=inp[1]); ptr, nb = dev[inp[0]]
        chk(cudart.cudaMemcpyAsync(ptr, x.ctypes.data, nb, K.cudaMemcpyHostToDevice, stream))
        if not ctx.execute_async_v3(stream):
            raise RuntimeError("execute_async_v3 failed")
        for n in outs:
            chk(cudart.cudaMemcpyAsync(host[n].ctypes.data, dev[n][0], dev[n][1], K.cudaMemcpyDeviceToHost, stream))
        chk(cudart.cudaStreamSynchronize(stream)); return host[outs[0]]
    return infer


def ort_infer(model):
    import onnxruntime as ort
    s = ort.InferenceSession(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in s.get_providers():
        raise RuntimeError("ONNX Runtime fell back to the CPU")
    n = s.get_inputs()[0].name; return lambda x: s.run(None, {n: x})[0]


def updater(infer):
    import cv2

    def update(im):
        h, w = im.shape[:2]; r = min(SIZE / h, SIZE / w); nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8); canvas[:nh, :nw] = cv2.resize(im, (nw, nh))
        o = infer(np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0))
        o = o.reshape(-1, o.shape[-1]); keep = o[:, 4] >= CONF; boxes, _ = o[keep, :4] / r, o[keep, 5]
        return len(boxes)
    return update


def load_frames(root, per_clip):
    import cv2
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*", "input"))):
        files = sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")))[:per_clip]
        out += [(os.path.basename(os.path.dirname(d)), cv2.imread(f)) for f in files]
    assert out, "no frames"; return out


def measure(update, frames, every, n, warm, max_lag=5):
    total = n + warm; tick, begin, end, nobj = (np.zeros(total, np.int64) for _ in range(4)); pc = time.perf_counter_ns
    for i in range(INIT):
        update(frames[i % len(frames)][1])
    t0 = pc() + 500_000_000
    for i in range(total):
        t = t0 + i * every * 1_000_000_000 // FPS; left = t - pc()
        if left > 3_000_000:
            time.sleep((left - 2_000_000) / 1e9)
        while pc() < t:
            pass
        begin[i] = pc(); nobj[i] = update(frames[i % len(frames)][1]); end[i] = pc(); tick[i] = t
        if end[i] - t > max_lag * every * 1_000_000_000 / FPS:
            raise RuntimeError("the board cannot keep up with one update every %d frames" % every)
    return [(i - warm, int(tick[i]), (end[i] - tick[i]) / 1e6, (end[i] - begin[i]) / 1e6, frames[i % len(frames)][0], int(nobj[i])) for i in range(warm, total)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--engine"); ap.add_argument("--onnx"); ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, nargs="+", default=[8, 2]); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--warm", type=int, default=500); ap.add_argument("--per-clip", type=int, default=100)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); frames = load_frames(a.frames, a.per_clip); det = {}; info = []
    with open(os.path.join(a.out, "orin_latency_per_update.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["frame_idx", "t_start_ns", "latency_ms", "service_ms", "runtime", "every", "clip", "n_objects"])
        for every in a.every:
            for rt, path, make in (("trt", a.engine, trt_infer), ("ort", a.onnx, ort_infer)):
                if not path:
                    continue
                if rt not in det:
                    det[rt] = updater(make(path))
                before = board_load(10); rows = measure(det[rt], frames, every, a.n, a.warm) if idle(before) else None; after = board_load(10); ok = rows is not None and idle(after)
                info.append(dict(runtime=rt, every=every, valid=ok, load_before=before, load_after=after)); print(info[-1], flush=True)
                for i, t, lat, srv, clip, k in rows if ok else []:
                    w.writerow([i, t, "%.4f" % lat, "%.4f" % srv, rt, every, clip, k])
    json.dump(info, open(os.path.join(a.out, "conditions.json"), "w"), indent=1)
