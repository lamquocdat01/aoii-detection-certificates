# Worst-case AoII certificates for networked monitoring over delayed links: traces, power logs and code

Everything needed to reproduce the numbers, tables and figures of the paper *"Worst-Case
Certificates for the Age of Incorrect Information in Networked Monitoring over Delayed
Links"*. This is release 1.2.0. `CHANGELOG.md` lists two errors of release 1.1.0 that change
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
| Workload, power model (Table IV, Section VIII) | `workload.py`, `sojourns.py` |
| Exhaustive enumeration of the history-threshold class | `enumerate_tables.py`, `kernels.py` |
| Exact designs, mixtures, budget guard, price of the certificate (Table V, Fig. S2) | `design.py`, `mixtures.py` |
| Markov and semi-Markov sources | `sources.py` |
| Equal-rate comparison, delay, wrong updates, tails, change of workload, infeasible budgets (Figs. 2 and 4, Tables V to VII) | `experiments.py` |
| Design and evaluation on 210 other splits of the clips (Table S9) | `splits.py` |
| Design on the smoothed state, updates that return the unfiltered detector output (Table S8) | `smoothed.py` |
| Run lengths against the bounds (Fig. 3) | `run_lengths.py`, `worst_case.py` |
| Depth of the class, phase, Proposition 4, offline bound | `class_size.py`, `phases.py`, `tail_bound.py`, `offline_bound.py` |
| Coordinate-descent heuristic (Algorithm S1), run times | `algorithm1.py`, `timing.py` |
| Budget guard with a tuned base rule (exploratory), feasibility boundary | `guard_tuned.py`, `boundary.py` |
| Sanity checks of the implementation (Table S20) | `sanity_checks.py` |
| Design at the delay implied by a latency log of your own | `design_from_latency_log.py` |
| Simulation engine | `fasteval.py`, `slotsim.py` |

## Data

```
data/frame_scores.parquet    one row per frame: dataset, video, frame, score, g_t
data/frame_scores.csv        the same table as CSV
data/events.csv              one row per event: dataset, video, event_id, onset, duration
data/power/*.csv             raw 10 Hz board-power logs, one file per run
data/power/orin_results.csv  run-level summary (mean watts, fps, inference fps, metadata)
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

* Device: NVIDIA Jetson Orin Nano 8 GB, default power mode. Update: one inference of the
  detector at 640 px under two runtimes.
* Power: onboard INA3221 rails read at 10 Hz, 60 s warm-up and 300 s of logging per run.
  Idle and always-on points have three runs, each duty-cycle point has one.
* Power model: `P(a) = 4.938 + 6.915 a` W, R^2 = 0.9990.
* Delay: only the mean inference latency was recorded (56.8 ms and 37.4 ms). It corresponds
  to d = 2 slots of 33.3 ms. There is no per-inference latency distribution in this release.

## Licence and citation

Code: MIT (`LICENSE`). Data: CC BY 4.0, except the LASIESTA-derived rows (CC BY-SA 4.0); see
`LICENSE-DATA`. Citation: `CITATION.cff`.
