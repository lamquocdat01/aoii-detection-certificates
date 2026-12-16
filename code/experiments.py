#!/usr/bin/env python3
"""Experiments with the enumerated designs (results/design.json), with and without the budget guard.
seed = 42.  Budget = interval rate, zero tolerance.  Stages and outputs:
  equal_rate -> equal_rate.json, delay -> delay.json, errors -> errors.json, tails -> tails.json,
  shift -> shift.json, infeasible -> infeasible.json"""
import json, math, sys
import numpy as np
import fasteval as F
import kernels as R
import mixtures as L
import design as DD
import sources as SRC
import slotsim as ST

DES = lambda: json.load(open(F.RESULTS / "design.json", encoding="utf-8"))
vids, keys, train, test = R.setup()
tr, te, full = F.Pack(vids, train), F.Pack(vids, test), F.Pack(vids, keys)
LAMB = [0.07, 0.08, 0.09, 0.1, 0.11, 0.125, 0.14, 0.16, 0.18, 0.2, 0.225, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]


def per_ds(K, A, d):
    return dict(lo=(K,) * 6, hi=(K,) * 6, theta=0.0, d=d, A=A)


def equal_rate():
    """A family = the schedules that one design method returns at the budgets LAMB; its curve is the lower envelope of the per-clip
    mixtures of these schedules on the held-out clips.  Markov: cost on the fitted chain, budget on the design clips, as in design.py."""
    W = L.boot_W(len(te.lens)); out = dict(seed=F.SEED, d=2, nboot=L.NBOOT, budget="interval rate", rows=[]); fams = {}
    E = L.Enum(2); Es = L.Enum(2, "enum_semimarkov_d2"); so, sT, sn = Es.sums(lambda l: True)
    mk, _ = SRC.markov_pack(vids, train); sm, _ = SRC.semi_markov_pack(vids, train)
    for A in (7, 15):
        hist = set(); grid = [a for a in LAMB if a >= 1 / (A + 1) - 1e-12]
        for ab in grid:
            r = E.design(DD.IS["train"], A, ab); hist |= {r["lo"], r["hi"]}
        pairs = [(a, b) for a in range(2, A + 2) for b in range(2, A + 2)]; om = R.tabs_sums(mk, pairs, 2); ot = R.tabs_sums(tr, pairs, 2); mark = set()
        ok = np.flatnonzero(Es.mx <= A + 1); short = set()
        for ab in grid:
            m = R.best_mix(om[:, 0], R.slack(ot[:, 1], ot[:, 2], 0, 0, ab)); mark |= {pairs[m[1]], pairs[m[2]]}
            c = R.slack(so[ok, 1], so[ok, 2], sT, sn, ab)
            for lam in np.geomspace(0.02, 50, 24):
                short.update(ok[np.argpartition(so[ok, 0] + lam * c, 300)[:300]].tolist())
        st = [Es.tab(i) for i in sorted(short)]; os_ = R.tabs_sums(sm, st, 2); semi = set()
        for ab in grid:
            m = R.best_mix(os_[:, 0], R.slack(os_[:, 1], os_[:, 2], 0, 0, ab)); semi |= {st[m[1]], st[m[2]]}
        f = dict(periodic=L.per_family(te, A, 2)); D = dict(periodic=[(K, K) for K in range(2, A + 2)], history=sorted(hist), markov=sorted(mark), semi_markov=sorted(semi))
        for k in ("history", "markov", "semi_markov"):
            f[k] = np.stack([R.pc(te, t, 2) for t in D[k]]).astype(float)
        S = np.concatenate([vids[k]['S'] for k in train]); taus = np.unique(np.quantile(S, 1 - np.linspace(0.01, 0.99, 50)))
        f['gate'] = np.stack([DD.gate_pc(vids, te, t, A + 1, 2) for t in taus]); D['gate'] = taus.tolist()
        fams[A] = (f, D)
    one = np.ones(len(te.lens)); Ln = te.lens.astype(float)
    for A, ab in L.CFG5:
        f, D = fams[A]; row = dict(A=A, abar=ab, families={}, diffs={})
        v = {k: at(f[k], one, ab) for k in f}; b = {k: np.array([np.nan if (x := at(f[k], w, ab)) is None else x for w in W]) for k in f}; den = W @ Ln
        for k in f:
            row["families"][k] = dict(J=None if v[k] is None else v[k] / te.T, n_designs=len(D[k]), designs=D[k], ci95=L.ci(b[k] / den))
        for k in ("markov", "periodic", "semi_markov"):
            row["diffs"]["history_minus_" + k] = dict(point=(v["history"] - v[k]) / te.T, ci95=L.ci((b["history"] - b[k]) / den), rel=v["history"] / v[k] - 1)
        # the history-threshold design of Table V against every family at its own realised rate, and every baseline against periodic sampling at the budget
        des = DES(); o = L.mix_pc(te, des["designs"][f"d2|train|{A}|{ab}"]); pe = R.pc(te, (round(1 / ab),) * 2, 2).astype(float)
        row["design_vs"] = {k: L.vs_family(o, f[k], te, W) for k in f if k != "history"}; row["vs_periodic"] = {}
        for k in ("markov_bc", "semi_markov"):
            row["vs_periodic"][k] = L.compare(L.mix_pc(te, des["baselines"][f"{k}|{A}|{ab}"], 2), pe, te, W)
        row["vs_periodic"]["oracle"] = L.compare(L.mix_pc(te, des["designs"][f"d2|test|{A}|{ab}"]), pe, te, W); gt = des["baselines"][f"gate|{A}|{ab}"]
        if gt:
            row["vs_periodic"]["gate"] = L.compare((1 - gt["theta"]) * DD.gate_pc(vids, te, gt["tau_lo"], A + 1, 2) + gt["theta"] * DD.gate_pc(vids, te, gt["tau_hi"], A + 1, 2), pe, te, W)
        out["rows"].append(row); print(A, ab, {k: x["J"] and round(x["J"], 4) for k, x in row["families"].items()}, {k: (round(x["point"], 4), np.round(x["ci95"], 4).tolist()) for k, x in row["diffs"].items()}, flush=True)
    for r in out["rows"]:
        print(r["A"], r["abar"], "design vs", {k: (x["gain"] and round(x["gain"], 4), np.round(x["gain_ci95"], 3).tolist()) for k, x in r["design_vs"].items()}, "vs periodic", {k: round(x["gain"], 3) for k, x in r["vs_periodic"].items()}, flush=True)
    L.jdump("equal_rate.json", out)
    f, _ = fams[15]; x = np.linspace(0.07, 0.55, 97); curve = dict(rate=x)
    for k in f:
        curve[k] = [None if (q := at(f[k], one, a)) is None else q / te.T for a in x]
    out["curve_A15"] = curve
    L.jdump("equal_rate.json", out)


def at(fam, w, r):
    return L.at_rate(fam, w, r)


def delay(ds_list=(2, 3, 4), name="delay.json"):
    D = DES(); W = L.boot_W(len(te.lens)); out = dict(per_frame_logs="none recorded", sensitivity=[], jitter=[], mismatch=[])
    for A, ab in L.CFG5:
        for d in ds_list:
            x = D["designs"][f"d{d}|train|{A}|{ab}"]; g = D["guards"][f"d{d}|train|{A}|{ab}"]; K = round(1 / ab); Kp = max(K, d)
            per = R.pc(te, (Kp, Kp), d).astype(float); s, o = L.stats(L.mix_run(te, x, A + 1, dmin=d), te)
            gA, gl, go = L.run(te, g["table"], A + 1, d, guard=g)
            out["sensitivity"].append(dict(A=A, abar=ab, d=d, design=x, history=s, periodic=dict(K=Kp, J=L.J(per, te), rate=L.rate(per)), vs_periodic=L.compare(o, per, te, W),
                                           equal_rate=L.vs_family(o, L.per_family(te, A, d), te, W), guarded=dict(J=L.J(go, te), rate=L.rate(go), supAlag=int(gl.max()), vs_periodic=L.compare(go, per, te, W))))
            r = out["sensitivity"][-1]; print("delay", A, ab, d, "per %.4f hist %.4f gain %.3f %s guard %.4f gain %.3f supAlag %d" % (r["periodic"]["J"], s["J"], r["vs_periodic"]["gain"], np.round(r["vs_periodic"]["gain_ci95"], 3), L.J(go, te), r["guarded"]["vs_periodic"]["gain"], s["supAlag"]), flush=True)
        if ds_list != (2, 3, 4):
            continue
        x3 = D["designs"][f"d3|train|{A}|{ab}"]; g3 = D["guards"][f"d3|train|{A}|{ab}"]; K = max(3, round(1 / ab)); jj = []; pj = []; gj = []
        for rep in range(5):
            kw = dict(dmin=2, dmax=3, dref=3, seed=F.SEED + 100 * rep)
            jj.append(L.stats(L.mix_run(te, x3, A + 1, **kw), te)[0]); pj.append(L.stats(L.mix_run(te, per_ds(K, A, 3), A + 1, **kw), te)[0])
            a, al, o = L.run(te, g3["table"], A + 1, guard=g3, **kw); gj.append(dict(J=L.J(o, te), a=L.rate(o), supAlag=int(al.max())))
        agg = lambda z: dict(J=float(np.mean([q["J"] for q in z])), J_range=[min(q["J"] for q in z), max(q["J"] for q in z)], a=float(np.mean([q["a"] for q in z])), supAlag_wrt_dmax=max(q["supAlag"] for q in z))
        out["jitter"].append(dict(A=A, abar=ab, design_d=3, delays=[2, 3], bound=A, history=agg(jj), guarded=agg(gj), periodic=dict(K=K, **agg(pj))))
        print("  jitter", A, ab, out["jitter"][-1]["history"], out["jitter"][-1]["periodic"]["J"], flush=True)
        x2 = D["designs"][f"d2|train|{A}|{ab}"]
        for dp in (3, 4):
            s, _ = L.stats(L.mix_run(te, x2, A + 1, dmin=dp), te); s2, _ = L.stats(L.mix_run(te, x2, A + 1, dmin=dp, dref=2), te)
            out["mismatch"].append(dict(A=A, abar=ab, design_d=2, actual_d=dp, history=s, supAlag_wrt_design_ref=s2["supAlag"], bound=A))
    L.jdump(name, out)


def errors():
    D = DES(); out = dict(note="synthetic verdict errors on the recorded state; 5 seeds", rows=[])
    for A, ab in L.CFG5:
        x = D["designs"][f"d2|train|{A}|{ab}"]; g = D["guards"][f"d2|train|{A}|{ab}"]; Kp = round(1 / ab)
        def go(nm, **kw):
            if nm == "guarded":
                a, al, o = L.run(te, g["table"], A + 1, 2, guard=g, **kw); return [(1.0, a, al, o)]
            return L.mix_run(te, x if nm == "history" else per_ds(Kp, A, 2), A + 1, dmin=2, **kw)
        for nm, K in (("history", A + 1), ("guarded", A + 1), ("periodic", Kp)):
            base, _ = L.stats(go(nm), te)
            for kind in ("miss", "false_alarm", "both"):
                for eps in (0.01, 0.05, 0.1):
                    q = []; tail = np.zeros(3)
                    for rep in range(5):
                        pr = go(nm, em=eps if kind != "false_alarm" else 0.0, ef=eps if kind != "miss" else 0.0, seed=F.SEED + 1000 * rep)
                        q.append(L.stats(pr, te)[0]); tail += [sum(p[0] * (p[2] >= j * K).mean() for p in pr) / 5 for j in (1, 2, 3)]
                    Jm = float(np.mean([z["J"] for z in q]))
                    out["rows"].append(dict(A=A, abar=ab, policy=nm, kind=kind, eps=eps, J=Jm, J_clean=base["J"], rel=Jm / base["J"] - 1, a=float(np.mean([z["a"] for z in q])), a_clean=base["a"],
                                            tail=tail.tolist(), bound=[eps ** j for j in (1, 2, 3)], holds=bool(all(tail[j] <= eps ** (j + 1) + 1e-15 for j in range(3)))))
        print("errors", A, ab, all(r["holds"] for r in out["rows"]), flush=True)
    L.jdump("errors.json", out)


def tails():
    D = DES(); out = dict(rows=[], runs={})
    def runs(pack, parts, K, d=2):
        by = {}
        for p in parts:
            for n, N in ST.runs_vs_N(pack.g, p[1], pack.starts, pack.lens, d):
                by[int(N)] = max(by.get(int(N), 0), int(n))
        return dict(max_by_N={str(N): v for N, v in sorted(by.items())}, holds=all(v <= N * K + d - 1 for N, v in by.items()), worst_ratio=max(v / (N * K + d - 1) for N, v in by.items()))
    for A, ab in L.CFG5:
        x = D["designs"][f"d2|train|{A}|{ab}"]; g = D["guards"][f"d2|train|{A}|{ab}"]; Kp = round(1 / ab)
        for nm, K, pr in (("history", A + 1, L.mix_run(te, x, A + 1, dmin=2)), ("guarded", A + 1, [(1.0, *L.run(te, g["table"], A + 1, 2, guard=g))]), ("periodic", Kp, L.mix_run(te, per_ds(Kp, A, 2), A + 1, dmin=2))):
            s, _ = L.stats(pr, te); out["rows"].append(dict(A=A, abar=ab, policy=nm, K=K, test=s, lag_bound=K - 1, runs=runs(te, pr, K)))
            r = out["rows"][-1]; print("tails", A, ab, nm, s, r["runs"]["holds"], round(r["runs"]["worst_ratio"], 2), flush=True)
    x = D["designs"]["d2|train|15|0.125"]
    out["runs"] = dict(history=runs(full, L.mix_run(full, x, 16, dmin=2), 16), periodic8=runs(full, L.mix_run(full, per_ds(8, 15, 2), 16, dmin=2), 8))
    L.jdump("tails.json", out)


def shift():
    D = DES(); out = dict(rows=[], phase=[])
    for hold, trn, orc in (("sparse", "train_nonsparse", "sparse"), *[(ds, f"not_{ds}", f"only_{ds}") for ds in F.DATASETS]):
        p = F.Pack(vids, DD.keyset(vids, keys, train, orc)); W = L.boot_W(len(p.lens))
        for A, ab in L.CFG5:
            x = D["designs"][f"d2|{trn}|{A}|{ab}"]; g = D["guards"][f"d2|{trn}|{A}|{ab}"]; K = round(1 / ab); per = R.pc(p, (K, K), 2).astype(float); fam = L.per_family(p, A, 2); oo = L.mix_pc(p, D["designs"][f"d2|{orc}|{A}|{ab}"])
            row = dict(held_out=hold, n_videos=len(p.lens), A=A, abar=ab, periodic=dict(K=K, J=L.J(per, p)), oracle=dict(J=L.J(oo, p)))
            for nm, o in (("history", L.mix_pc(p, x)), ("guarded", L.guard_pc(p, g))):
                row[nm] = dict(J=L.J(o, p), rate=L.rate(o), rate_over_budget=L.rate(o) / ab, vs_periodic=L.compare(o, per, p, W), equal_rate=L.vs_family(o, fam, p, W))
            row["guarded"].update(B=g["B"], table=g["table"], vs_history=L.compare(L.guard_pc(p, g), L.mix_pc(p, x), p, W)); out["rows"].append(row)
            h, q = row["history"], row["guarded"]
            print("shift %-9s %2d %.3f | per %.4f orc %.4f | hist %.4f a/ab %.2f eq %+.3f %s | guard B%d %.4f a/ab %.2f bud %+.3f %s eq %+.3f %s" % (hold, A, ab, row["periodic"]["J"], row["oracle"]["J"], h["J"], h["rate_over_budget"],
                  h["equal_rate"]["gain"] if h["equal_rate"]["gain"] is not None else np.nan, np.round(h["equal_rate"]["gain_ci95"], 3), g["B"], q["J"], q["rate_over_budget"], q["vs_periodic"]["gain"], np.round(q["vs_periodic"]["gain_ci95"], 3), q["equal_rate"]["gain"] if q["equal_rate"]["gain"] is not None else np.nan, np.round(q["equal_rate"]["gain_ci95"], 3)), flush=True)
    L.jdump("shift.json", out)


def infeasible():
    D = DES(); out = dict(abar=0.125, rows=[]); x = D["designs"]["d2|train|15|0.125"]; g = D["guards"]["d2|train|15|0.125"]; P = lambda a: 4.9381 + 6.9155 * a
    hp = L.mix_run(te, x, 16, dmin=2); gp = [(1.0, *L.run(te, g["table"], 16, 2, guard=g))]; pp = L.mix_run(te, per_ds(8, 15, 2), 16, dmin=2)
    for A in (3, 5, 7):
        ii = D["designs"][f"d2|train|{A}|1/{A+1}"]; o = L.mix_pc(te, ii); j8 = L.stats(pp, te)[0]
        row = dict(A=A, i_relax=dict(A_new=7, policy="periodic 8", J=j8["J"]), ii_raise=dict(abar_new=1 / (A + 1), increase=8 / (A + 1) - 1, design=ii, J=L.J(o, te), rate=L.rate(o), power=[P(0.125), P(1 / (A + 1))]))
        for nm, pr in (("iii_history", hp), ("iii_guarded", gp), ("iii_periodic8", pp)):
            s, _ = L.stats(pr, te); row[nm] = dict(J=s["J"], rate=s["a"], frac_lag_gt_A=float(sum(p[0] * (p[2] > A).mean() for p in pr)), frac_true_gt_A=float(sum(p[0] * (p[1] > A).mean() for p in pr)), supAlag=s["supAlag"])
        out["rows"].append(row); print("infeasible", json.dumps(row, default=lambda z: z.tolist()), flush=True)
    L.jdump("infeasible.json", out)


if __name__ == "__main__":
    for s in sys.argv[1:] or ("equal_rate", "delay", "errors", "tails", "shift", "infeasible"):
        globals()[s](); print("done", s, flush=True)
