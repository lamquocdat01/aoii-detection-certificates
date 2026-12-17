#!/usr/bin/env python3
"""Collect every number used in the paper -> results/numbers.json"""
import json
import fasteval as F
J = lambda n: json.load(open(F.RESULTS / n, encoding="utf-8"))
m, p, b3, b4, b5, b6, b7, b8, D, t, ga = (J(x) for x in ("main.json", "price.json", "equal_rate.json", "delay.json", "errors.json", "tails.json", "shift.json", "infeasible.json", "design.json", "timing.json", "guard_tuned.json"))
out = dict(seed=42, d=2, budget="interval rate sum(n_i-1)/sum(U_i), pooled, zero tolerance", bootstrap="2000 video resamples, designs fixed")
def cmpd(c): return dict(reduction=c["gain"], ci95=c["gain_ci95"], diff=c["diff"], diff_ci95=c["ci95"])
def row(r):
    h, g = r["history"], r["guarded"]
    o = dict(periodic=r["periodic"]["J"], history=h["J"], history_rate=h["rate"], design=dict(lo=h["lo"], hi=h["hi"], theta=h["theta"]), vs_periodic=cmpd(h["vs_periodic"]), vs_periodic_equal_rate=cmpd(h["vs_periodic_equal_rate"]),
             oracle=r["oracle"]["J"], oracle_gap=r["oracle_gap"], guarded=g["J"], guarded_rate=g["rate"], guarded_max_clip_rate=g["max_clip_rate"], guarded_B=g["B"], guarded_vs_periodic=cmpd(g["vs_periodic"]), guarded_vs_periodic_equal_rate=cmpd(g["vs_periodic_equal_rate"]))
    for k in ("markov_raw", "markov_bc", "semi_markov"):
        if k in r: o[k] = dict(J=r[k]["J"], rate=r[k]["rate"], history_reduction=cmpd(r[k]["history_vs"]))
    if "gate" in r: o["gate"] = r["gate"]
    if "algorithm1" in r: a = r["algorithm1"]; o["algorithm1"] = dict(J=a["J"], rate=a["rate"], train_gap=a["train_gap"], enum_minus_alg1=a["enum_minus_alg1"]["diff"], ci95=a["enum_minus_alg1"]["ci95"], vs_periodic=cmpd(a["vs_periodic"]))
    return o
out["main_table"] = {f"d{r['d']}|A{r['A']}|{r['abar']}": row(r) for r in m["rows"]}
h = out["main_table"]["d2|A15|0.125"]; out["headline"] = dict(config="d=2, A=15, abar=0.125, held-out", periodic=h["periodic"], history=h["history"], rate=h["history_rate"], reduction_vs_periodic=h["vs_periodic"], reduction_equal_rate=h["vs_periodic_equal_rate"], reduction_vs_markov_bc=h["markov_bc"]["history_reduction"], oracle_gap=h["oracle_gap"], with_guard=h["guarded_vs_periodic"], guarded_rate=h["guarded_rate"], gate_ratio=h["gate"]["J"] / h["history"])
s = lambda r: (r["markov_bc"]["J"] - r["semi_markov"]["J"]) / (r["markov_bc"]["J"] - r["history"])
out["semi_markov_share"] = {k: s(out["main_table"][k]) for k in ("d2|A15|0.125", "d2|A15|0.25")}
out["price_of_certificate"] = [dict(A=r["A"], abar=r["abar"], periodic=r["periodic"], optimal=r["optimal"] and r["optimal"]["J"], price=r["price"], algorithm1_gap=r.get("algorithm1_gap"), status=r["optimal"] and r["optimal"]["status"]) for r in p["rows"]]
out["price_boundary_A7_vs_A15"] = [dict(abar=b["abar"], J7=b["J7"], J15=b["J15"], price=b["J7"] / b["J15"] - 1) for b in p["boundary"]]
out["zero_delay_full"] = [dict(abar=x["abar"], periodic=x["periodic"], optimal=x["optimal"]["J"], change=x["change"]) for x in p["d0"]]
out["equal_rate"] = [dict(A=r["A"], abar=r["abar"], J={k: v["J"] for k, v in r["families"].items()}, diffs=r["diffs"], history_design_vs_family={k: cmpd(x) for k, x in r["design_vs"].items()}, baseline_vs_periodic={k: cmpd(x) for k, x in r["vs_periodic"].items()}) for r in b3["rows"]]
out["delay"] = [dict(A=r["A"], abar=r["abar"], d=r["d"], history=r["history"]["J"], periodic=r["periodic"]["J"], vs_periodic=cmpd(r["vs_periodic"]), equal_rate=cmpd(r["equal_rate"])) for r in b4["sensitivity"]]
out["shift"] = [dict(held_out=r["held_out"], A=r["A"], abar=r["abar"], history={k: r["history"][k] for k in ("J", "rate", "rate_over_budget")}, equal_rate=cmpd(r["history"]["equal_rate"]), guarded={k: r["guarded"][k] for k in ("J", "rate", "rate_over_budget")}, guarded_vs_periodic=cmpd(r["guarded"]["vs_periodic"]), guarded_equal_rate=cmpd(r["guarded"]["equal_rate"])) for r in b7["rows"]]
out["errors_bound_holds"] = dict(cases=len(b5["rows"]), all=all(r["holds"] for r in b5["rows"]))
out["tail_worst_ratio_history"] = max(r["runs"]["worst_ratio"] for r in b6["rows"] if r["policy"] == "history" and r["abar"] != 0.125 or r["policy"] == "history" and r["A"] == 15)
out["infeasible_options"] = b8["rows"]; out["runtime_s"] = t
out["guard_tuned_exploratory"] = [dict(evaluation=r["evaluation"], A=r["A"], abar=r["abar"], table=r["guard"]["table"], B=r["guard"]["B"], J=r["J"], rate=r["rate"], vs_periodic=cmpd(r["vs_periodic"])) for r in ga["rows"]]
# parts that exist only in this release; skipped when their result files are absent (regression on older data)
for k, n in (("workload", "workload"), ("power", "power"), ("latency", "latency"), ("source_check", "source_check"), ("offline", "offline"), ("class_size", "class_size"), ("phases", "phases"), ("worst_case", "worst_case"), ("tail_bound", "tail_bound"), ("boundary", "boundary"), ("run_lengths", "run_lengths"), ("tails", "tails"), ("errors", "errors"), ("delay_detail", "delay"), ("design", "design"), ("sanity", "sanity"), ("smoothed", "smoothed"), ("splits", "splits")):
    if (F.RESULTS / f"{n}.json").exists():
        out[k] = J(f"{n}.json")
json.dump(out, open(F.RESULTS / "numbers.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(out["headline"], indent=0)); print(out["semi_markov_share"], out["tail_worst_ratio_history"], out["errors_bound_holds"])
