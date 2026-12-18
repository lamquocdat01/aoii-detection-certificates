# Worst-case certificates and their limits for the AoII over delayed links: traces, power logs and code

Everything needed to reproduce the numbers, tables and figures of the paper *"Worst-Case
Certificates and Their Limits for the Age of Incorrect Information over Delayed
Links"*. This is release 1.2.2. `CHANGELOG.md` lists two errors of release 1.1.0 that change
published values; please do not use release 1.1.0 for new work.

## Reproduction

```bash
python -m venv .venv            # Python 3.11 was used
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python code/reproduce.py
```

`reproduce.py` runs all stages in order and compares `results/numbers.json` with
`expected/numbers.json`, key by key. The exit code is 0 only if every value agrees.
Wall-clock times are not compared. All random seeds are fixed (seed 42).

* The exhaustive enumeration (`enumerate_tables.py`, and the first run of `splits.py` and
  `smoothed.py`) takes several hours on a laptop with eight threads and writes about 6 GB of
  arrays to `cache/` (or to the folder in the variable `AOII_CACHE`). Their SHA-256 values are in `expected/enumeration_sha256.txt`.
* The other stages take one to two hours. `python code/reproduce.py --skip-enumeration` runs
  only these and needs the arrays.
* `python code/reproduce.py --compare-only` compares existing results.

Tables and macros of the paper: `python code/make_tex.py` (folder `results/tex`). Figures:
`python code/make_figures.py` (folder `figures`).

## What the code computes

| Part of the paper | Script |
|---|---|
| Workload, power model (Table III, Section VIII) | `workload.py`, `sojourns.py` |
| Exhaustive enumeration of the history-threshold class | `enumerate_tables.py`, `kernels.py` |
| Exact designs, mixtures, budget guard, price of the certificate (Table IV, Fig. S2) | `design.py`, `mixtures.py` |
| Markov and semi-Markov sources | `sources.py` |
| Equal-rate comparison, delay, wrong updates, tails, change of workload, infeasible budgets (Figs. 2 and S3, Tables IV, V, S5 and S19) | `experiments.py` |
| Design and evaluation on 210 other splits of the clips (Table S9) | `splits.py` |
| Design on the smoothed state, updates that return the unfiltered detector output (Table S8) | `smoothed.py` |
| Run lengths against the bounds (Fig. 3) | `run_lengths.py`, `worst_case.py` |
| Depth of the class, phase, Proposition 4, offline bound | `class_size.py`, `phases.py`, `tail_bound.py`, `offline_bound.py` |
| Coordinate-descent heuristic (Algorithm S1), run times | `algorithm1.py`, `timing.py` |
| Budget guard with a tuned base rule (exploratory), feasibility boundary | `guard_tuned.py`, `boundary.py` |
| Sanity checks of the implementation (Table S22) | `sanity_checks.py` |
| Temporal order of the frames of every clip (Section S13) | `check_frame_order.py` |
| Latency of single updates (Table S20) | `latency.py`; measured on the board with `measure_latency_jetson.py` |
| Design at the delay implied by a latency log of your own | `design_from_latency_log.py` |
| Simulation engine | `fasteval.py`, `slotsim.py` |

## Data

```
data/frame_scores.parquet    one row per frame: dataset, video, frame, score, g_t
data/frame_scores.csv        the same table as CSV
data/events.csv              one row per event: dataset, video, event_id, onset, duration
data/power/*.csv             raw 10 Hz board-power logs, one file per run
data/power/orin_results.csv  run-level summary (mean watts, fps, inference fps, metadata)
data/latency/orin_latency_per_update.csv  one row per update of the latency measurement
data/latency/orin_latency_meta.json       conditions of the latency measurement
```

* `g_t` is the binary state of the paper. It is the **output of an object detector**, not a
  human annotation: `g_t = 1` if YOLO26s-seg (input 640 px, confidence threshold 0.25, all
  classes) reports at least one object in the frame.
* `score` is the output of a motion gate (background-subtraction front end). Only the gate
  baseline uses it.
* Within a clip the rows are in temporal order. An event is a maximal run of frames with
  `g_t = 1`; `events.csv` is derived from the frame table by `build_events.py`.

| Source dataset | DOI | Clips | Events | Frames |
|---|---|---|---|---|
| CDnet2014 | 10.1109/CVPRW.2014.126 | 53 | 2516 | 118173 |
| LASIESTA | 10.1016/j.cviu.2016.08.005 | 48 | 393 | 18425 |
| BMC | 10.1007/978-3-642-37410-4_25 | 20 | 261 | 29991 |
| **Total** | | **121** | **3170** | **166589** |

Videos and frames are not redistributed. See `LICENSE-DATA` for provenance and terms.

## Measurement of update cost and delay

Two detectors appear here, and they are not the same model. The state `g_t` comes from **YOLO26s-seg**. The latency of
single updates was measured with this model. The power logs were taken earlier with **YOLO26s**, the detection
variant.

**Latency** (`data/latency`, release 1.2.1): YOLO26s-seg, input 640 px, confidence 0.25, NVIDIA Jetson Orin Nano 8 GB,
15 W power mode, no other job on the board. Runtimes: TensorRT (FP16 engine) and ONNX Runtime (CUDA).

* A camera clock runs at 30 fps and an update takes every 8th or every 2nd frame (`every`). Four conditions with
  10 000 consecutive updates each, after 500 warm-up updates. Do not pool the conditions.
* `latency_ms`: result available minus frame ready (decoded, in memory, at its camera tick). It contains
  pre-processing, inference with the copies to and from the GPU, the score threshold and the boxes, and waiting for a late
  previous update. `service_ms`: the same without the waiting. Decoding, masks and transmission are not included.
* Other columns: `frame_idx` (update number), `t_start_ns` (camera tick on a monotonic clock), `runtime`, `clip`,
  `n_objects`. The frames are from six CDnet2014 clips, 100 consecutive frames each, repeated.
* Delay in slots of 33.3 ms: `d = ceil(latency / slot)`. `latency.py` gives the quantiles.

**Power** (`data/power`): YOLO26s, one clip. Onboard INA3221 rails read at 10 Hz, 60 s warm-up and 300 s of logging
per run. Idle and always-on points have three runs, each duty-cycle point (ONNX Runtime) has one. Every frame is decoded and
pre-processed, also when no update is made.

* Power model: `P(a) = 4.938 + 6.915 a` W, R^2 = 0.9990, for YOLO26s under ONNX Runtime. The coefficients for YOLO26s-seg were not measured.
* The mean latencies of these runs (56.8 ms with ONNX Runtime, 37.4 ms with TensorRT) are for YOLO26s and contain the
  decoding of the image. The paper does not use them.

## Licence and citation

Code: MIT (`LICENSE`). Data: CC BY 4.0, except the LASIESTA-derived rows (CC BY-SA 4.0); see
`LICENSE-DATA`. Citation: `CITATION.cff`.
