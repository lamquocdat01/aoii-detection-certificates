#!/usr/bin/env python3
"""Write every number and every result table of the paper from results/*.json.
Output folder: AOII_TEX (default results/tex): numbers_r1.tex and tab_*.tex."""
import json
import os
from pathlib import Path
import numpy as np
import fasteval as F

OUT = Path(os.environ.get("AOII_TEX", F.RESULTS / "tex")); OUT.mkdir(parents=True, exist_ok=True)
J = lambda n: json.load(open(F.RESULTS / f"{n}.json", encoding="utf-8"))
MAC = {}


share = lambda v: f"{100 * v:.1f}" if 0.99 <= v < 1 else f"{100 * v:.0f}"
def m(name, val):
    assert name.isalpha() and name not in MAC, name
    MAC[name] = str(val)


f4 = lambda x: f"{x:.4f}"
f3 = lambda x: f"{x:.3f}"
th = lambda n: f"{int(n):,}".replace(",", "\\,")
pc = lambda x, k=1: f"{100 * x:.{k}f}".replace("-", "$-$") if x < 0 else f"{100 * x:.{k}f}"
sg = lambda x, k=1: ("$-$" if x < -10 ** -(k + 3) else "") + f"{abs(100 * x):.{k}f}"
ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"
row = lambda r, A, ab, d=2: next(x for x in r if x["A"] == A and abs(x["abar"] - ab) < 1e-9 and x.get("d", d) == d)
tab = lambda t: "(" + ",".join(map(str, t[:3])) + "$\\mid$" + ",".join(map(str, t[3:])) + ")"


def table(name, spec, head, rows, pre=""):
    body = " \\\\\n".join(r if isinstance(r, str) else " & ".join(map(str, r)) for r in rows)
    body = body.replace("\\midrule \\\\", "\\midrule")
    (OUT / f"tab_{name}.tex").write_text(f"{pre}\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8", newline="\n")


def workload():
    w = J("workload"); t = w["total"]; s = w["sparse"]
    m("nVideos", t["videos"]); m("nEvents", th(t["events"]["n"])); m("nSlots", th(t["slots"])); m("inEvent", pc(t["in_event"])); m("meanD", f"{t['events']['mean']:.1f}"); m("medD", f"{t['events']['median']:.0f}"); m("cvD", f"{t['events']['cv']:.1f}")
    m("meanS", f"{t['silences']['mean']:.1f}"); m("medS", f"{t['silences']['median']:.0f}"); m("cvS", f"{t['silences']['cv']:.1f}"); m("singleD", pc(t["events"]["single"], 0)); m("singleS", pc(t["silences"]["single"], 0)); m("shortD", pc(t["events"]["le4"], 0)); m("shortS", pc(t["silences"]["le4"], 0))
    m("nTrain", w["train"]["videos"]); m("nTest", w["test"]["videos"]); m("nTestEvents", th(w["test"]["events"]["n"])); m("nTestSlots", th(w["test"]["slots"])); m("nSparse", s["videos"]); m("sparseInEvent", pc(s["in_event"])); m("nSparseTrain", w["sparse_in_train"])
    m("clipMin", th(w["clip_length"][0])); m("clipMed", th(w["clip_length"][1])); m("clipMax", th(w["clip_length"][2]))
    m("trainMeanD", f"{w['train']['events']['mean']:.1f}"); m("trainMeanS", f"{w['train']['silences']['mean']:.1f}")
    cite = dict(CDnet2014="wang2014cdnet", LASIESTA="cuevas2016lasiesta", BMC="vacavant2012bmc"); rows = []
    for r in w["rows"]:
        rows.append([f"{r['name']}~\\cite{{{cite[r['name']]}}}", r["videos"], th(r["slots"]), pc(r["in_event"]), th(r["events"]["n"]), f"{r['events']['mean']:.1f}", f"{r['silences']['mean']:.1f}"])
        m({"CDnet2014": "nCD", "LASIESTA": "nLAS", "BMC": "nBMC"}[r["name"]], r["videos"])
    rows.append("\\midrule"); rows.append(["Total", t["videos"], th(t["slots"]), pc(t["in_event"]), th(t["events"]["n"]), f"{t['events']['mean']:.1f}", f"{t['silences']['mean']:.1f}"])
    for nm, r in (("Sparse subset", s), ("Design split", w["train"]), ("Held-out split", w["test"])):
        rows.append([nm, r["videos"], th(r["slots"]), pc(r["in_event"]), th(r["events"]["n"]), f"{r['events']['mean']:.1f}", f"{r['silences']['mean']:.1f}"])
    table("workload", "@{}lrrrrrr@{}", "Source & Clips & Slots & In event & Events & \\multicolumn{2}{c}{Mean length} \\\\\n & & & (\\%) & & event & silence", rows)
    p = J("power"); m("Wzero", f"{p['W0']:.2f}"); m("slopeW", f"{p['slope']:.2f}"); m("rsq", f"{p['r2']:.4f}"); m("latORT", f"{p['mean_latency_ms']['ort']:.1f}"); m("latTRT", f"{p['mean_latency_ms']['trt']:.1f}"); m("slotMs", f"{p['slot_ms']:.1f}")


def main_table():
    M = J("main")["rows"]; E = J("equal_rate")["rows"]; D = J("design"); rows = []
    for A, ab in ((7, 0.125), (7, 0.25), (15, 0.125), (15, 0.25), (15, 0.5)):
        r = row(M, A, ab); h, g = r["history"], r["guarded"]; triv = abs(h["vs_periodic"]["diff"]) < 1e-12
        c = lambda x: "0" if triv else f"{sg(x['gain'])} {ci(x['gain_ci95'])}"
        gt = r.get("gate")
        rows.append([A, ab, f4(r["periodic"]["J"]), f4(h["J"]), f4(h["rate"]), c(h["vs_periodic"]), c(h["vs_periodic_equal_rate"]), f4(g["J"]), f4(g["rate"]), *(["0"] * 2 if abs(g["vs_periodic"]["diff"]) < 1e-12 else [f"{sg(g[k]['gain'])} {ci(g[k]['gain_ci95'])}" for k in ("vs_periodic", "vs_periodic_equal_rate")]),
                     f4(r["markov_bc"]["J"]) if "markov_bc" in r else "--", f4(r["semi_markov"]["J"]) if "semi_markov" in r else "--", f4(gt["J"]) if gt else "--", f4(r["oracle"]["J"])])
    table("mainfull", "@{}rrrrrllrrllrrrr@{}", " & & Periodic & \\multicolumn{4}{c}{History-threshold schedule} & \\multicolumn{4}{c}{\\ldots{} with budget guard} & Markov & Semi-Mk. & Gate & Oracle \\\\\n\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\n$A$ & $\\bar a$ & $J$ & $J$ & rate & reduction (\\%) & equal rate (\\%) & $J$ & rate & reduction (\\%) & equal rate (\\%) & $J$ & $J$ & $J$ & $J$", rows, "\\setlength{\\tabcolsep}{4pt}\n")
    for nm, A, ab in (("Lo", 15, 0.125), ("Mid", 15, 0.25), ("Hi", 15, 0.5)):
        r = row(M, A, ab); h, g = r["history"], r["guarded"]
        m("per" + nm, f4(r["periodic"]["J"])); m("hist" + nm, f4(h["J"])); m("rate" + nm, f4(h["rate"])); m("red" + nm, sg(h["vs_periodic"]["gain"])); m("redCI" + nm, ci(h["vs_periodic"]["gain_ci95"])); m("eq" + nm, sg(h["vs_periodic_equal_rate"]["gain"])); m("eqCI" + nm, ci(h["vs_periodic_equal_rate"]["gain_ci95"]))
        m("grd" + nm, f4(g["J"])); m("grdRate" + nm, f4(g["rate"])); m("grdRed" + nm, sg(g["vs_periodic"]["gain"])); m("grdCI" + nm, ci(g["vs_periodic"]["gain_ci95"])); q = g["vs_periodic_equal_rate"]; m("grdEq" + nm, sg(q["gain"])); m("grdEqCI" + nm, ci(q["gain_ci95"])); m("grdMaxClip" + nm, f4(g["max_clip_rate"])); m("bucket" + nm, g["B"])
        m("orc" + nm, f4(r["oracle"]["J"])); m("orcGap" + nm, sg(r["oracle_gap"]))
        for k, q in (("markov_raw", "mkRaw"), ("markov_bc", "mkBc"), ("semi_markov", "semi")):
            if k in r:
                m(q + nm, f4(r[k]["J"])); m(q + "Rate" + nm, f4(r[k]["rate"])); m(q + "Red" + nm, sg(r[k]["history_vs"]["gain"])); m(q + "CI" + nm, ci(r[k]["history_vs"]["gain_ci95"]))
        if r.get("gate"):
            m("gate" + nm, f4(r["gate"]["J"])); m("gateRatio" + nm, f"{r['gate']['J'] / h['J']:.1f}")
        a = r["algorithm1"]; m("algJ" + nm, f4(a["J"])); m("algGap" + nm, sg(a["train_gap"])); m("algDiff" + nm, ("$-$" if a["enum_minus_alg1"]["diff"] < 0 else "") + f4(abs(a["enum_minus_alg1"]["diff"]))); m("algCI" + nm, "[" + ", ".join(("$-$" if v < 0 else "") + f4(abs(v)) for v in a["enum_minus_alg1"]["ci95"]) + "]")
        if "semi_markov" in r and "markov_bc" in r and r["markov_bc"]["J"] != h["J"]:
            m("semiShare" + nm, pc((r["markov_bc"]["J"] - r["semi_markov"]["J"]) / (r["markov_bc"]["J"] - h["J"]), 0))
        x = D["designs"][f"d2|train|{A}|{ab}"]; m("tabLo" + nm, tab(x["lo"])); m("tabHi" + nm, tab(x["hi"])); m("theta" + nm, f"{x['theta']:.2f}"); m("thetaC" + nm, f"{1 - x['theta']:.2f}"); m("trainJ" + nm, f4(x["J"])); m("rateTabLo" + nm, f3(x["rate_lo"])); m("rateTabHi" + nm, f3(x["rate_hi"]))
        e = row(E, A, ab); assert abs(e["design_vs"]["periodic"]["gain"] - h["vs_periodic_equal_rate"]["gain"]) < 1e-9
        for k, q in (("markov", "mkEq"), ("semi_markov", "semiEq"), ("gate", "gateEq")):
            if e["design_vs"][k]["gain"] is not None:
                m(q + nm, sg(e["design_vs"][k]["gain"])); m(q + "CI" + nm, ci(e["design_vs"][k]["gain_ci95"]))
    c = lambda x: f"{sg(x['gain'])} {ci(x['gain_ci95'])}"; col = []
    for ab in (0.125, 0.25):
        r = row(M, 15, ab); e = row(E, 15, ab); h, g = r["history"], r["guarded"]; v, w = e["vs_periodic"], e["design_vs"]
        col.append([[f4(r["periodic"]["J"]), f4(ab), "--", c(w["periodic"])], [f4(h["J"]), f4(h["rate"]), c(h["vs_periodic"]), "--"], [f4(g["J"]), f4(g["rate"]), c(g["vs_periodic"]), "--"], [f4(r["markov_bc"]["J"]), f4(r["markov_bc"]["rate"]), c(v["markov_bc"]), c(w["markov"])],
                    [f4(r["semi_markov"]["J"]), f4(r["semi_markov"]["rate"]), c(v["semi_markov"]), c(w["semi_markov"])], [f4(r["gate"]["J"]), f4(r["gate"]["rate"]), c(v["gate"]), c(w["gate"])], [f4(r["oracle"]["J"]), f4(r["oracle"]["rate"]), c(v["oracle"]), "--"]])
    names = ["Periodic", "History-threshold", "\\ldots{} with budget guard", "Markov", "Semi-Markov", "Gate", "Oracle"]
    table("main", "@{}lrrllrrll@{}", " & \\multicolumn{4}{c}{$\\bar a=0.125$} & \\multicolumn{4}{c}{$\\bar a=0.25$} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nSchedule & $J$ & rate & vs.\\ periodic & history vs.\\ it & $J$ & rate & vs.\\ periodic & history vs.\\ it", [[n, *x, *y] for n, x, y in zip(names, *col)], "\\setlength{\\tabcolsep}{4pt}\n")
    r = row(M, 7, 0.125); m("perSeven", f4(r["periodic"]["J"]))


def price():
    P = J("price"); g = lambda A, ab: next(r for r in P["rows"] if r["A"] == A and r["abar"] == ab); b = {round(x["abar"], 3): x for x in P["boundary"]}
    m("priceSeven", pc(g(7, 0.125)["price"], 0)); m("priceThree", pc(g(3, 0.25)["price"], 0)); m("fullPerLo", f4(g(7, 0.125)["periodic"])); m("fullOptLo", f4(g(15, 0.125)["optimal"]["J"]))
    for nm, a in (("A", 0.13), ("B", 0.135), ("C", 0.175)):
        m("priceAt" + nm, pc(b[a]["J7"] / b[a]["J15"] - 1, 0 if a == 0.13 else 1))
    for nm, x in zip(("Lo", "Mid", "Hi"), P["d0"]):
        m("zeroRed" + nm, pc(-x["change"], 0))
    m("priceThreeJ", f4(g(3, 0.25)["optimal"]["J"])); m("priceThreeRef", f4(g(15, 0.25)["optimal"]["J"])); m("priceMaxGap", max(g(15, 0.125)["optimal"]["lo"] + g(15, 0.125)["optimal"]["hi"]))
    table("price", "@{}rrrr@{}", "$\\bar a$ & $J$ at $A=7$ & $J$ at $A=15$ & price (\\%)", [[f"{x['abar']:g}", f4(x["J7"]), f4(x["J15"]), pc(x["J7"] / x["J15"] - 1)] for x in P["boundary"]])
    table("zero", "@{}rrrr@{}", "$\\bar a$ & periodic & history & reduction (\\%)", [[x["abar"], f4(x["periodic"]), f4(x["optimal"]["J"]), pc(-x["change"])] for x in P["d0"]])


def delay():
    S = J("delay"); rows = []
    for A, ab in ((15, 0.125), (15, 0.25), (15, 0.5)):
        for d in (2, 3, 4):
            r = row(S["sensitivity"], A, ab, d); c = lambda x: "0" if abs(x["diff"]) < 1e-12 else f"{sg(x['gain'])} {ci(x['gain_ci95'])}"
            rows.append([ab if d == 2 else "", d, f4(r["periodic"]["J"]), f4(r["history"]["J"]), c(r["vs_periodic"]), f4(r["guarded"]["J"]), c(r["guarded"]["vs_periodic"]), r["history"]["supAlag"], r["history"]["supA"]])
            if ab < 0.5:
                q = ("Lo" if ab == 0.125 else "Mid") + {2: "Two", 3: "Three", 4: "Four"}[d]; m("dRed" + q, sg(r["vs_periodic"]["gain"])); m("dCI" + q, ci(r["vs_periodic"]["gain_ci95"])); m("dGrd" + q, sg(r["guarded"]["vs_periodic"]["gain"]))
        if ab < 0.5:
            rows.append("\\midrule")
    table("delay", "@{}rrrrlrlrr@{}", "$\\bar a$ & $d$ & periodic & history & reduction (\\%) & guarded & reduction (\\%) & $\\max\\Alag$ & $\\max A$", rows)
    rows = [[r["A"], r["abar"], f4(r["history"]["J"]), f4(r["guarded"]["J"]), f4(r["periodic"]["J"]), r["history"]["supAlag_wrt_dmax"], r["bound"]] for r in S["jitter"]]
    table("jitter", "@{}rrrrrrr@{}", "$A$ & $\\bar a$ & history & guarded & periodic & max.\\ counter & bound", rows)
    rows = [[r["A"], r["abar"], r["actual_d"], f4(r["history"]["J"]), r["history"]["supAlag"], r["supAlag_wrt_design_ref"], r["bound"]] for r in S["mismatch"]]
    table("mismatch", "@{}rrrrrrr@{}", "$A$ & $\\bar a$ & $d'$ & $J$ & vs.\\ $X_{t-d'}$ & vs.\\ $X_{t-2}$ & $A$", rows)
    m("misRef", max(r["supAlag_wrt_design_ref"] for r in S["mismatch"] if r["A"] == 15)); m("misRefSeven", max(r["supAlag_wrt_design_ref"] for r in S["mismatch"] if r["A"] == 7)); m("misOwn", max(r["history"]["supAlag"] for r in S["mismatch"] if r["A"] == 15))


def shift():
    S = J("shift")["rows"]; rows = []
    nm = dict(sparse="Sparse", CDnet2014="CDnet2014", LASIESTA="LASIESTA", BMC="BMC"); short = []
    for k in nm:
        for ab in (0.125, 0.25):
            r = next(x for x in S if x["held_out"] == k and x["A"] == 15 and x["abar"] == ab); h, g = r["history"], r["guarded"]
            rows.append([nm[k] if ab == 0.125 else f"({r['n_videos']} clips)", ab, f4(r["periodic"]["J"]), f4(h["J"]), f"{h['rate_over_budget']:.2f}", f"{sg(h['equal_rate']['gain'])} {ci(h['equal_rate']['gain_ci95'])}", f4(g["J"]), f"{g['rate_over_budget']:.2f}", f"{sg(g['vs_periodic']['gain'])} {ci(g['vs_periodic']['gain_ci95'])}", f"{sg(g['equal_rate']['gain'])} {ci(g['equal_rate']['gain_ci95'])}"])
            short.append([rows[-1][i] for i in (0, 1, 4, 5, 7, 9)])
            q = {"sparse": "Sp", "CDnet2014": "Cd", "LASIESTA": "La", "BMC": "Bm"}[k] + ("Lo" if ab == 0.125 else "Mid")
            m("sh" + q, f"{h['rate_over_budget']:.2f}"); m("shEq" + q, sg(h["equal_rate"]["gain"])); m("shEqCI" + q, ci(h["equal_rate"]["gain_ci95"])); m("shG" + q, sg(g["vs_periodic"]["gain"])); m("shGabs" + q, pc(abs(g["vs_periodic"]["gain"]))); m("shGCI" + q, ci(g["vs_periodic"]["gain_ci95"])); m("shGEq" + q, sg(g["equal_rate"]["gain"])); m("shGEqCI" + q, ci(g["equal_rate"]["gain_ci95"]))
    table("shift", "@{}lrrlrl@{}", " & & \\multicolumn{2}{c}{Without guard} & \\multicolumn{2}{c}{With guard} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nHeld out & $\\bar a$ & rate$/\\bar a$ & equal rate & rate$/\\bar a$ & equal rate", short, "\\setlength{\\tabcolsep}{2.4pt}\n")
    table("shiftfull", "@{}lrrrrlrrll@{}", " & & Periodic & \\multicolumn{3}{c}{History} & \\multicolumn{4}{c}{History with guard} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-10}\nHeld out & $\\bar a$ & $J$ & $J$ & rate$/\\bar a$ & equal rate (\\%) & $J$ & rate$/\\bar a$ & at the budget (\\%) & equal rate (\\%)", rows, "\\setlength{\\tabcolsep}{3.5pt}\n")


def infeasible():
    I = J("infeasible")["rows"]; rows = []
    for r in I[:2]:
        q = {3: "Three", 5: "Five"}[r["A"]]; b = r["ii_raise"]
        for lab, x in (("relax to $A=7$, periodic 8", dict(J=r["i_relax"]["J"], rate=0.125, v=0)), (f"raise $\\bar a$ to {b['rate']:.3f}, periodic {r['A'] + 1}", dict(J=b["J"], rate=b["rate"], v=0)),
                       ("keep both, history", dict(J=r["iii_history"]["J"], rate=r["iii_history"]["rate"], v=r["iii_history"]["frac_lag_gt_A"])), ("keep both, guarded", dict(J=r["iii_guarded"]["J"], rate=r["iii_guarded"]["rate"], v=r["iii_guarded"]["frac_lag_gt_A"])), ("keep both, periodic 8", dict(J=r["iii_periodic8"]["J"], rate=r["iii_periodic8"]["rate"], v=r["iii_periodic8"]["frac_lag_gt_A"]))):
            rows.append([r["A"] if lab.startswith("relax") else "", lab, f4(x["J"]), f"{x['rate']:.3f}", f"{100 * x['v']:.2f}"])
        m("infHist" + q, f"{100 * r['iii_history']['frac_lag_gt_A']:.2f}"); m("infPer" + q, f"{100 * r['iii_periodic8']['frac_lag_gt_A']:.2f}"); m("infRaiseJ" + q, f4(b["J"])); m("infRaise" + q, pc(b["increase"], 0)); m("infPow" + q, f"{100 * (b['power'][1] / b['power'][0] - 1):.0f}")
        if r["A"] == 3:
            rows.append("\\midrule")
    table("infeasible", "@{}rlrrr@{}", "$A$ & Option at $\\bar a=0.125$ & $J$ & rate & $\\Alag>A$ (\\%)", rows)


def others():
    T = J("tails")["rows"]; g = lambda nm, A, ab: next(r for r in T if r["policy"] == nm and r["A"] == A and r["abar"] == ab)["test"]
    for q, nm in (("Hist", "history"), ("Per", "periodic"), ("Grd", "guarded")):
        x = g(nm, 15, 0.125); m("sup" + q, x["supA"]); m("suplag" + q, x["supAlag"]); m("pnn" + q, x["p99"]); m("pnnn" + q, x["p999"])
    rows = [[r["A"], r["abar"], r["policy"], f4(r["test"]["J"]), r["test"]["p99"], r["test"]["p999"], r["test"]["supA"], r["test"]["supAlag"], r["lag_bound"]] for r in T]
    table("tails", "@{}rrlrrrrrr@{}", "$A$ & $\\bar a$ & schedule & $J$ & 99\\% & 99.9\\% & $\\max A$ & $\\max\\Alag$ & required $A$", rows)
    rows = []
    for r in J("run_lengths")["rows"]:
        if (r["policy"] == "history" and r["A"] == 15) or (r["policy"] == "periodic" and r["A"] == 15):
            Ns = [str(n) for n in range(1, 6)]; rows.append([r["abar"], tab(r["table"]) if r["policy"] == "history" else f"periodic {r['K']}", *[f"{r['longest'][n]}/{r['bound'][n]}" if n in r["longest"] else "--" for n in Ns], r["sup"]])
    table("runs", "@{}rlrrrrrr@{}", "$\\bar a$ & schedule & $N=1$ & 2 & 3 & 4 & 5 & $\\max A$", rows)
    R = {(r["abar"], tuple(r["table"])): r for r in J("run_lengths")["rows"] if r["A"] == 15}; D = J("design")["designs"]["d2|train|15|0.125"]; m("shareNone", pc(R[(0.125, tuple(D["lo"]))]["share_N1"], 0))
    W = J("worst_case")["rows"]; U = {tuple(x["table"]): x for x in W}; m("nWorst", len(U)); assert all(r["holds"] and r["attained"] for r in W)
    rows = [["periodic " + str(r["K"]) if len(r["table"]) == 2 else tab(r["table"]), r["K"], r["kappa"], r["kappa_min"], *r["exact"][:8]] for r in U.values()]
    table("worst", "@{}lrrrrrrrrrrr@{}", "schedule & $K$ & $\\kappa$ & $\\kappa'$ & $N=1$ & 2 & 3 & 4 & 5 & 6 & 7 & 8", rows, "\\setlength{\\tabcolsep}{3pt}\n")
    er = J("errors")["rows"]; m("nErr", len(er)); assert all(r["holds"] for r in er); e = lambda nm, ab, k, ep: next(r for r in er if r["policy"] == nm and r["A"] == 15 and r["abar"] == ab and r["kind"] == k and r["eps"] == ep)
    for q, ep in (("One", 0.01), ("Five", 0.05), ("Ten", 0.1)):
        m("errHist" + q, f4(e("history", 0.125, "both", ep)["J"])); m("errPer" + q, f4(e("periodic", 0.125, "both", ep)["J"])); m("errRate" + q, f4(e("history", 0.125, "both", ep)["a"])); m("errGrd" + q, f4(e("guarded", 0.125, "both", ep)["J"])); m("errGrdRate" + q, f4(e("guarded", 0.125, "both", ep)["a"]))
    rows = [[r["abar"], r["policy"], f"{r['eps']:g}", f4(r["J"]), f4(r["a"]), *["0" if x == 0 else f"{1e4 * x:.2g}" if x < 1e-2 else f"{1e4 * x:.0f}" for x in r["tail"]]] for r in er if r["A"] == 15 and r["kind"] == "both" and r["abar"] < 0.5]
    table("errors", "@{}rlrrrrrr@{}", "$\\bar a$ & schedule & $\\varepsilon$ & $J$ & rate & $j=1$ & $j=2$ & $j=3$", rows)
    C = J("class_size")["rows"]; rows = [[r["A"], r["abar"], r["C"], th(r["n_tables"]), tab(r["lo"]), tab(r["hi"]), f4(r["train_J"]), f4(r["test_J"]), f4(r["test_rate"]), "0" if abs(r["vs_periodic"]["diff"]) < 1e-12 else f"{sg(r['vs_periodic']['gain'])} {ci(r['vs_periodic']['gain_ci95'])}"] for r in C if not (r["A"] == 7 and r["abar"] == 0.125)]
    table("class", "@{}rrrrllrrrl@{}", "$A$ & $\\bar a$ & $C$ & tables & lower-rate table & higher-rate table & $J$ design & $J$ held out & rate & reduction (\\%)", rows)
    c = {r["C"]: r for r in C if r["A"] == 15 and r["abar"] == 0.125}; m("classOne", sg(c[1]["vs_periodic"]["gain"])); m("classOneCI", ci(c[1]["vs_periodic"]["gain_ci95"])); m("classTwo", sg(c[2]["vs_periodic"]["gain"])); m("classThree", sg(c[3]["vs_periodic"]["gain"])); m("nTables", th(c[3]["n_tables"]))
    H = J("phases"); rows = [[r["K"], f4(r["test_mean"]), f4(r["test_min"]), f4(r["test_max"]), f4(r["test_phase0"]), r["best_on_train"], f4(r["test_at_best_on_train"])] for r in H["rows"]]
    table("phase", "@{}rrrrrrr@{}", "$K$ & mean & min & max & phase 0 & best on design split & its held-out $J$", rows)
    p = {r["K"]: r for r in H["rows"]}[8]; m("phMin", f4(p["test_min"])); m("phMax", f4(p["test_max"])); m("phMean", f4(p["test_mean"])); m("phBest", f4(p["test_at_best_on_train"])); t8 = next(t for t in H["tail"] if t["K"] == 8); i = t8["n"].index(9); m("phTail", f"{100 * t8['mean'][i]:.2f}"); m("phTailBound", f"{100 * t8['bound'][i]:.1f}"); m("phLagThree", f"{100 * max(0, 8 - 4) / 8:.0f}")
    B = J("tail_bound"); q = B["quantiles"]; table("quant", "@{}rrr@{}", "$\\epsilon$ & measured & bound", [[f"$10^{{-{i}}}$", q[k]["measured"], q[k]["bound"]] for i, k in ((2, "0.01"), (3, "0.001"), (4, "0.0001"))])
    m("pD", f"{B['p_event']:.4f}"); m("pS", f"{B['p_silence']:.4f}"); m("lamT", f"{B['lam']:.4f}"); m("supPerFull", B["sup"])
    O = J("offline")["configs"]; o = next(x for x in O if x["A"] == 15 and x["abar"] == 0.125); m("offLB", f4(o["R800"]["LB"])); m("offRatio", f"{o['history_over_bound']:.1f}")
    table("offline", "@{}rrrrrr@{}", "$A$ & $\\bar a$ & offline bound & oracle & history & history/bound", [[x["A"], x["abar"], f4(x["R800"]["LB"]), f4(x["oracle"]), f4(x["history"]), f"{x['history_over_bound']:.2f}"] for x in O])
    t = J("timing")["train|15"]; m("tEnum", f"{t['enumeration_s'] / 60:.0f}"); m("tAlg", f"{t['algorithm1_s']:.0f}")
    G = [r for r in J("guard_tuned")["rows"] if r["evaluation"] == "test" and r["design"] == "train"]; g1 = row(G, 15, 0.125); m("tunedRedLo", sg(g1["vs_periodic"]["gain"])); m("tunedCILo", ci(g1["vs_periodic"]["gain_ci95"]))
    rows = [[r["A"], r["abar"], tab(r["guard"]["table"]), r["guard"]["B"], f4(r["J"]), f4(r["rate"]), f"{sg(r['vs_periodic']['gain'])} {ci(r['vs_periodic']['gain_ci95'])}"] for r in G if abs(r["vs_periodic"]["diff"]) > 1e-12]
    table("tuned", "@{}rrlrrrl@{}", "$A$ & $\\bar a$ & base table & $B$ & $J$ & rate & reduction (\\%)", rows)
    A1 = J("main")["rows"]; rows = [[r["A"], r["abar"], f4(r["train_J"]), sg(r["algorithm1"]["train_gap"], 2), f4(r["history"]["J"]), f4(r["algorithm1"]["J"]), "0" if abs(r["algorithm1"]["enum_minus_alg1"]["diff"]) < 1e-12 else ("$-$" if r["algorithm1"]["enum_minus_alg1"]["diff"] < 0 else "") + f4(abs(r["algorithm1"]["enum_minus_alg1"]["diff"])) + " [" + ", ".join(("$-$" if v < 0 else "") + f4(abs(v)) for v in r["algorithm1"]["enum_minus_alg1"]["ci95"]) + "]"] for r in A1 if r["d"] == 2]
    table("heuristic", "@{}rrrrrrl@{}", "$A$ & $\\bar a$ & $J$ design (exact) & gap (\\%) & $J$ held out & heuristic held out & difference", rows)
    s = J("source_check"); z = J("sanity"); m("nRunsCor", f"{z['cor_tables']['runs'] / 1e6:.0f}"); m("nSanityRuns", th(z["run_bound"]["runs"])); m("nGuardUpd", th(z["guard"]["updates"]))
    rows = [["Theorem~1(a)", "adversary against schedulers that observe the state", th(z["thm1_sensor"]["trials"])], ["Proposition~1", "tightness of the constants", th(z["p5_sojourn"]["cases"])], ["Theorem~2", "runs of random capped schedules, $d$ up to $2K+1$", th(z["run_bound"]["runs"])], ["Corollaries~1, 4", "constructions that attain the bounds", th(z["p4_dense"]["cor1_cases"] + z["p4_dense"]["cor4_cases"])],
            ["Corollary~3", f"runs of random tables, all sources on {z['cor_tables']['horizon']} slots", th(z["cor_tables"]["runs"])], ["Corollary~4(iii)", "pairs of table and source", th(z["cor4_tables"]["sources"])], ["Proposition~3", "configurations, all sources and phases", th(z["random_phase"]["configurations"])], ["Proposition~5", "cases for parts (ii) and (iv)", th(z["p6_initial"]["cases"] + z["p1_design_ref"]["cases"])], ["Proposition~6", "cases with exact probabilities", th(z["loss_error"]["cases"])], ["Theorem~3", "updates under random base rules, exact arithmetic", th(z["guard"]["updates"])], ["Proposition~7", "pairs of schedules on finite clips", th(z["p12_clip"]["pairs"])]]
    table("sanity", "@{}llr@{}", "Statement & What is run & Cases", rows)


def robustness():
    S = J("smoothed"); w = S["workload"]; m("smChanged", f"{100 * S['share_of_slots_changed']:.1f}"); m("smEvents", th(w["events"]["n"])); m("smMedD", f"{w['events']['median']:.0f}"); m("smMedS", f"{w['silences']['median']:.0f}"); m("smSingleD", pc(w["events"]["single"], 0))
    g = lambda ab, c: next(r for r in S["rows"] if r["abar"] == ab and r["case"] == c); nm = {"exact": ("", "smoothed state", "smoothed traces"), "raw verdicts, design on smoothed": ("RawS", "detector output", "smoothed traces"), "raw verdicts, design of the paper": ("Raw", "detector output", "original traces")}; rows = []
    for ab, q in ((0.125, "Lo"), (0.25, "Mid")):
        for c, (k, u, ds) in nm.items():
            r = g(ab, c); p, e = r["vs_periodic"], r["equal_rate"]; a = "sm" + (k or "Red") + q; m(a, sg(p["gain"])); m("sm" + k + "CI" + q, ci(p["gain_ci95"])); m("sm" + k + "Eq" + q, sg(e["gain"])); m("sm" + k + "EqCI" + q, ci(e["gain_ci95"]))
            rows.append([ab if not k else "", u, ds, f4(r["periodic"]), f4(r["history"]), f4(r["rate"]), f"{sg(p['gain'])} {ci(p['gain_ci95'])}", f"{sg(e['gain'])} {ci(e['gain_ci95'])}"])
        if ab == 0.125:
            rows.append("\\midrule")
    table("smoothed", "@{}rllrrrll@{}", "$\\bar a$ & update returns & design on & periodic & history & rate & reduction (\\%) & equal rate (\\%)", rows)
    S = J("splits"); m("spN", S["splits"]); rows = []; M = {r["abar"]: r for r in J("main")["rows"] if r["A"] == 15 and r["d"] == 2}; E = {r["abar"]: r for r in J("equal_rate")["rows"] if r["A"] == 15}
    for ab, q in ((0.125, "Lo"), (0.25, "Mid")):
        z = S["summary"][str(ab)]; h, gd = M[ab]["history"], M[ab]["guarded"]
        for k, lab, p, v in (("reduction", "history vs.\\ periodic", "spRed", h["vs_periodic"]["gain"]), ("equal_rate", "\\ldots{} at equal rate", "spEq", h["vs_periodic_equal_rate"]["gain"]), ("vs_markov", "\\ldots{} vs.\\ Markov, both at the budget", "spMk", M[ab]["markov_bc"]["history_vs"]["gain"]), ("guarded_reduction", "guarded vs.\\ periodic", "spGrd", gd["vs_periodic"]["gain"]), ("guarded_equal_rate", "\\ldots{} at equal rate", "spGrdEq", gd["vs_periodic_equal_rate"]["gain"])):
            x = z[k]; m(p + "Med" + q, sg(x["median"])); m(p + "Low" + q, sg(x["p5"])); m(p + "High" + q, sg(x["p95"])); m(p + "Min" + q, sg(x["min"])); m(p + "Pos" + q, share(x['share_positive']))
            rows.append([ab if k == "reduction" else "", lab, sg(v), sg(x["median"]), sg(x["p5"]), sg(x["p95"]), sg(x["min"]), sg(x["max"]), share(x['share_positive'])])
        m("spRate" + q, f4(z["rate"]["median"])); m("spRank" + q, f"{100 * np.mean([r[str(ab)]['reduction'] < h['vs_periodic']['gain'] for r in S['rows']]):.0f}")
        if ab == 0.125:
            rows.append("\\midrule")
    table("splits", "@{}rlrrrrrrr@{}", "$\\bar a$ & comparison & main split & median & 5\\% & 95\\% & min & max & share${}>0$", rows, "\\setlength{\\tabcolsep}{3pt}\n")


def latency():
    """latency of single updates (YOLO26s-seg); conditions are not pooled"""
    L = J("latency")["rows"]; rows = []; Q = {8: "Slow", 2: "Fast"}; R = {"trt": "Trt", "ort": "Ort"}; sh = lambda v: "100" if v == 1 else "0" if v == 0 else f"{np.floor(1e4 * v + 1e-9) / 100:.2f}"
    for r in L:
        a, s = r["latency_ms"], r["service_ms"]; k = "lat" + R[r["runtime"]] + Q[r["every"]]; assert a["n"] == 10000
        for nm, q in (("Med", "p50"), ("NN", "p99"), ("Max", "max")):
            m(k + nm, f"{a[q]:.1f}"); m(k + nm + "D", a["d"][q])
        m(k + "ShareTwo", sh(a["share_d_le"]["2"])); m(k + "ShareThree", sh(a["share_d_le"]["3"])); m(k + "ShareFour", sh(a["share_d_le"]["4"]))
        rows.append([r["name"], f"1/{r['every']}", *[f"{a[q]:.1f}" for q in ("p50", "p95", "p99", "max")], f"{s['p50']:.1f}", f"{s['max']:.1f}", *[a["d"][q] for q in ("p50", "p95", "p99", "max")], *[sh(a["share_d_le"][c]) for c in "234"]])
    m("latN", th(10000)); T = [r["latency_ms"]["max"] for r in L if r["runtime"] == "trt"]; m("latTrtMax", f"{max(T):.1f}"); slot = 1000 / 30
    m("latTrtMargin", f"{np.floor(10 * (2 * slot - max(T))) / 10:.1f}"); m("latOrtSlowMargin", f"{np.floor(10 * (3 * slot - next(r for r in L if (r['runtime'], r['every']) == ('ort', 8))['latency_ms']['max'])) / 10:.1f}")
    m("latClipSpread", f"{np.ceil(10 * max(max(r['clip_medians'].values()) - min(r['clip_medians'].values()) for r in L)) / 10:.1f}")
    M = json.load(open(F.DATA.parent / "latency" / "orin_latency_meta.json", encoding="utf-8"))["frames"]; assert M["cycled"]
    res = sorted(M["clips"].values(), key=lambda v: int(v.split("x")[0]) * int(v.split("x")[1])); m("latPerClip", M["per_clip"]); m("latFrames", M["per_clip"] * len(M["clips"]))
    m("latResMin", res[0].replace("x", "$\\times$")); m("latResMax", res[-1].replace("x", "$\\times$"))
    table("latency", "@{}lrrrrrrrrrrrrrr@{}", " & & \\multicolumn{4}{c}{latency (ms)} & \\multicolumn{2}{c}{service time (ms)} & \\multicolumn{4}{c}{delay $d$ (slots)} & \\multicolumn{3}{c}{share of updates (\\%)} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-12}\\cmidrule(l){13-15}\nRuntime & rate & median & 95\\,\\% & 99\\,\\% & max & median & max & median & 95\\,\\% & 99\\,\\% & max & $d\\le2$ & $d\\le3$ & $d\\le4$", rows, "\\setlength{\\tabcolsep}{4pt}\n")


for f in (workload, latency, main_table, price, delay, shift, infeasible, others, robustness):
    f()
(OUT / "numbers_r1.tex").write_text("%% generated by make_tex.py from the result files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in MAC.items()), encoding="utf-8", newline="\n")
print(len(MAC), "macros;", len(list(OUT.glob("tab_*.tex"))), "tables")
