# Changelog

## 1.2.2

* New: `check_frame_order.py` tests that the frames of every clip are stored in temporal order. For each clip it
  applies the permutation that sorting unpadded frame numbers as text produces, and its inverse, to `g_t`, and requires
  that the stored order has the fewest state changes summed over each dataset and that no clip is better explained by
  a permutation (fewer state changes and a higher correlation with `score`). All three datasets pass. On the traces of
  release 1.1.0 the check fails for LASIESTA.
* `make_tex.py` also writes the number and the resolutions of the frames of the latency measurement (from
  `data/latency/orin_latency_meta.json`).
* Title of the accompanying paper updated in the README and in `CITATION.cff`.
* Data and all other results are unchanged.

## 1.2.1

* **Detector of the power logs.** The power logs and the two mean latencies in `data/power` were taken with YOLO26s, the
  detection variant, and not with the YOLO26s-seg model that gives `g_t`. Earlier releases did not say so. The README and
  `workload.py` now do. No AoII value depends on these logs.
* New: latency of 40 000 single updates of YOLO26s-seg on the same board (`data/latency`, `latency.py`,
  `measure_latency_jetson.py`).
* `design_from_latency_log.py` also reads the format of `data/latency`.
* All results of release 1.2.0 that are computed from the traces are unchanged.

## 1.2.0

### Errors of release 1.1.0 that are corrected here

1. **Order of the frames of the LASIESTA clips** (`data/frame_scores.*`, `data/events.csv`).
   In the 48 LASIESTA clips the column `g_t` had been stored in the lexicographic order of the
   image file names (1, 10, 100, ...) while `score` was in temporal order. The frames of these
   clips were therefore scrambled in time with respect to `g_t`. The column is now in temporal
   order. LASIESTA has 393 events instead of 936, and the corpus 3170 instead of 3713. The rows
   of CDnet2014 and BMC are unchanged. Every number that was computed from the traces changes.
2. **Semi-Markov generator** (`holdout_delta.py`, function `synth`). In synthetic clips that
   started in the other state all labels were flipped, so that events received the lengths of
   silences and silences those of events. The generated source was in an event in 51 % of the
   slots instead of 79 %. The comparison with the semi-Markov design was affected. The generator
   is replaced by `sources.py`, whose output `results/source_check.json` compares both versions
   with the target distribution (function `swapped_pack` keeps the old one for this purpose).
3. **Description of `g_t`.** It was described as a ground-truth annotation. It is the output of
   an object detector.

### Changes of method

* Schedules are designed by exhaustive enumeration of the history-threshold class with depth
  up to 3. Coordinate descent is kept as a heuristic (`algorithm1.py`).
* The update budget is the rate of completed update intervals, without tolerance. Release
  1.1.0 used the number of updates per slot with a tolerance of 0.002.
* New: token-bucket budget guard, comparison at equal realised rate with bootstrap intervals,
  designs at delays 3 and 4, variable and misjudged delay, wrong updates, hold-out of the sparse
  clips and of each dataset, 210 other splits of the clips, design on a smoothed state, phase of
  periodic sampling, offline lower bound, exact worst-case
  search, design from a latency log.
* The scripts of release 1.1.0 are removed. They remain available under the tag `v1.1.0`.

## 1.1.0

First public release of traces, power logs and code.
