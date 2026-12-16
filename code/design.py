#!/usr/bin/env python3
"""Schedule design and the held-out main table.  seed = 42.
Stage `design`: every schedule used later, chosen WITHOUT the test videos -> results/design.json
Stage `price` : price of the certificate on the full corpus               -> results/price.json
Stage `test`  : held-out main table, heuristic vs enumeration, oracle     -> results/main.json"""
import json, sys, time
import numpy as np
import fasteval as F
import kernels as R
import mixtures as L
import algorithm1 as B1
import sojourns as B3
import sources as SRC

IS = dict(train=lambda l: l[1] == "train", test=lambda l: l[1] == "test", full=lambda l: True,
          train_nonsparse=lambda l: l[1] == "train" and l[2] == "dense", sparse=lambda l: l[2] == "sparse",
          **{f"not_{d}": (lambda l, d=d: l[0] != d) for d in F.DATASETS}, **{f"only_{d}": (lambda l, d=d: l[0] == d) for d in F.DATASETS})


def keyset(vids, keys, train, name):
    tr = set(train)
    lab = {k: (k[0], "train" if k in tr else "test", "sparse" if vids[k]["g"].mean() < 0.3 else "dense") for k in keys}
    return [k for k in keys if IS[name](lab[k])]


def algorithm1(pack, A, d):
    """coordinate-descent heuristic (14 multipliers, 4 starts); returns all found tables and their sums."""
    cd = B1.CD(pack, A, C=3, d=d)
    if d == 0:
        cd.kmin = 1
    tabs, _, _ = cd.algorithm1(np.random.default_rng(F.SEED), n_random=2)
    tabs = sorted({tuple(int(v) for v in t) for t in tabs if min(t) >= max(1, d)})
    return tabs, L.R.tabs_sums(pack, tabs, d)


def mixdict(tabs, o, pack, A, ab, d, crow=None, T=None):
    """two-schedule optimum over a list of tables; crow: rows used for the budget (default o)."""
    q = o if crow is None else crow
    m = R.best_mix(o[:, 0], R.slack(q[:, 1], q[:, 2], 0, 0, ab))
    return None if m is None else dict(A=A, abar=ab, d=d, lo=tabs[m[1]], hi=tabs[m[2]], theta=m[3], J=m[0] / (T or pack.T))


def design():
    vids, keys, train, test = R.setup(); P = {}
    pk = lambda n: P.setdefault(n, F.Pack(vids, keyset(vids, keys, train, n)))
    assert set(keyset(vids, keys, train, "train")) == set(train)
    out = dict(seed=F.SEED, budget="interval rate P3, zero tolerance, pooled over the design clips",
               rule="exhaustive, C <= 3, two-schedule mixture on the lower hull; per-clip draw", designs={}, guards={}, baselines={}, alg1={})
    for d in (2, 0, 3, 4):
        E = L.Enum(d)
        sets = [("train", L.CFG5)]
        if d == 2:
            sets += [("test", L.CFG5), ("train_nonsparse", L.CFG5), ("sparse", L.CFG5)]
            sets += [(f"{x}_{ds}", L.CFG5) for ds in F.DATASETS for x in ("not", "only")]
        if d == 0:
            sets += [("test", L.CFG5)]
        for nm, cfgs in sets:
            for A, ab in cfgs:
                r = E.design(IS[nm], A, ab)
                r["role"] = "oracle / held-out reference, never used for design" if nm in ("test", "sparse") or nm.startswith("only_") else "design"
                out["designs"][f"d{d}|{nm}|{A}|{ab}"] = r
                if r["role"] == "design":
                    out["guards"][f"d{d}|{nm}|{A}|{ab}"] = L.guard_design(pk(nm), r, A, ab, d)
                print(d, nm, A, ab, r["lo"], r["hi"], round(r["theta"], 3), "J %.4f rate %.4f" % (r["J"], r["rate"]),
                      {k: v for k, v in out["guards"].get(f"d{d}|{nm}|{A}|{ab}", {}).items() if k in ("B", "base", "J", "rate")}, flush=True)
        if d == 2:                                     # raised budgets, used by `infeasible`
            for A, ab in ((3, 0.25), (5, 1 / 6), (7, 0.125)):
                out["designs"][f"d2|train|{A}|1/{A+1}"] = E.design(IS["train"], A, ab)
        del E
        L.jdump("design.json", out)
    # Algorithm 1 under the same budget convention, TRAIN
    tr = pk("train")
    for A in (7, 15):
        t0 = time.time(); tabs, o = algorithm1(tr, A, 2); dt = time.time() - t0
        for ab in (0.125, 0.25, 0.5):
            out["alg1"][f"d2|train|{A}|{ab}"] = dict(**mixdict(tabs, o, tr, A, ab, 2), seconds=dt, n_found=len(tabs))
    L.jdump("design.json", out)
    baselines()


def baselines():
    vids, keys, train, test = R.setup(); tr = F.Pack(vids, train)
    out = json.load(open(F.RESULTS / "design.json", encoding="utf-8")); out["baselines"] = {}
    # Markov baselines: all pairs (K0,K1) on the mean-matched chain
    mk, fit = SRC.markov_pack(vids, train); out["markov_fit"] = fit
    for A in (7, 15):
        pairs = [(a, b) for a in range(2, A + 2) for b in range(2, A + 2)]
        om = R.tabs_sums(mk, pairs, 2); ot = R.tabs_sums(tr, pairs, 2)
        for ab in (0.125, 0.25, 0.5):
            out["baselines"][f"markov_raw|{A}|{ab}"] = mixdict(pairs, om, mk, A, ab, 2)
            out["baselines"][f"markov_bc|{A}|{ab}"] = mixdict(pairs, om, mk, A, ab, 2, crow=ot)
    # semi-Markov: exhaustive on 200k slots -> shortlist -> exact on 2M slots
    sm, sfit = SRC.semi_markov_pack(vids, train); out["semi_markov_fit"] = sfit
    E = L.Enum(2, "enum_semimarkov_d2"); o, T, n = E.sums(lambda l: True)
    for A in (7, 15):
        ok = np.flatnonzero(E.mx <= A + 1); short = set()
        for ab in (0.125, 0.25, 0.5):
            c = R.slack(o[ok, 1], o[ok, 2], T, n, ab)
            for lam in np.geomspace(0.02, 50, 24):
                short.update(ok[np.argpartition(o[ok, 0] + lam * c, 1000)[:1000]].tolist())
        tabs = [E.tab(i) for i in sorted(short)]
        om = R.tabs_sums(sm, tabs, 2)
        for ab in (0.125, 0.25, 0.5):
            out["baselines"][f"semi_markov|{A}|{ab}"] = dict(**mixdict(tabs, om, sm, A, ab, 2), shortlist=len(tabs))
    # capped content gate, threshold(s) from TRAIN
    S = np.concatenate([vids[k]["S"] for k in train]); taus = np.unique(np.quantile(S, 1 - np.linspace(0.01, 0.99, 50)))
    for A in (7, 15):
        G = np.array([gate_pc(vids, tr, t, A + 1, 2).sum(1) for t in taus])
        for ab in (0.125, 0.25, 0.5):
            m = R.best_mix(G[:, 0], R.slack(G[:, 1], G[:, 2], 0, 0, ab))
            out["baselines"][f"gate|{A}|{ab}"] = None if m is None else dict(tau_lo=float(taus[m[1]]), tau_hi=float(taus[m[2]]), theta=m[3], J=m[0] / tr.T)
    L.jdump("design.json", out)
    print("baselines done", flush=True)


def gate_pc(vids, pack, tau, K, d):
    o = np.zeros((3, len(pack.lens)))
    for i, k in enumerate(pack.keys):
        s = vids[k]["S"] >= tau; s = s.copy(); s[0] = True
        idx = np.flatnonzero(s); ups = []
        for a, b in zip(idx, np.append(idx[1:], len(s))):
            ups.append(np.arange(a, b, K))
        ups = np.concatenate(ups).astype(np.int64)
        o[:, i] = R.replay(pack.g, pack.runend, pack.starts[i], pack.lens[i], ups, d), len(ups) - 1, ups[-1]
    return o


def local_search(pack, start, vmax, lam, ab, d, three):
    """exhaustive 2- or 3-entry neighbourhood descent on sumA + lam * excess."""
    from itertools import combinations, product
    cur = tuple(start); val = None; pool = {}
    vals = np.arange(max(1, d), vmax + 1)
    while True:
        T = []
        for pos in combinations(range(6), 3 if three else 2):
            grid = np.array(list(product(vals, repeat=len(pos)))); t = np.tile(cur, (len(grid), 1)); t[:, pos] = grid; T.append(t)
        T = np.unique(np.concatenate(T), axis=0)
        o = R.tabs_sums(pack, T, d); f = o[:, 0] + lam * R.slack(o[:, 1], o[:, 2], 0, 0, ab)
        for i in np.argsort(f)[:500]:
            pool[tuple(int(v) for v in T[i])] = o[i]
        i = int(np.argmin(f))
        if val is not None and f[i] >= val - 1e-9:
            return pool
        val = f[i]; cur = tuple(int(v) for v in T[i])


def price():
    vids, keys, train, test = R.setup(); full = F.Pack(vids, keys)
    E = L.Enum(2); out = dict(d=2, workload="full corpus", rows=[], d0=[]); o, T, n = E.sums(IS["full"])
    fam = L.per_family(full, 127, 2).sum(2)
    tabs15, o1 = algorithm1(full, 15, 2); tabs7, o7 = algorithm1(full, 7, 2)
    for ab in (0.125, 0.25, 0.5):
        best = {}
        for A in (3, 7, 15):
            r = E.design(IS["full"], A, ab)
            if r is None:
                best[A] = None; continue
            best[A] = dict(**r, status="exact within the class C <= 3")
        # larger caps: the class has 31^6 / 127^6 tables; local search from the A = 15 optimum (upper bounds on J*)
        for A, three in ((31, True), (127, False)):
            b = best[15]; pool = {b["lo"]: None, b["hi"]: None}
            hi = b["hi"] if b["theta"] > 0 else b["lo"]
            c = {t: R.tabs_sums(full, [t], 2)[0] for t in pool}
            cl, ch = (R.slack(c[t][1], c[t][2], 0, 0, ab) for t in (b["lo"], hi))
            lam = (c[b["lo"]][0] - c[hi][0]) / (ch - cl) if ch != cl else 0.0
            pool = dict(c)
            for st in {b["lo"], hi}:
                pool.update(local_search(full, st, A + 1, lam, ab, 2, three))
            if A == 127 and best.get(31):
                for t in (best[31]["lo"], best[31]["hi"]):
                    pool.update(local_search(full, t, A + 1, lam, ab, 2, three))
            tb = list(pool); m = R.best_mix(np.array([pool[t][0] for t in tb]), np.array([R.slack(pool[t][1], pool[t][2], 0, 0, ab) for t in tb]))
            best[A] = dict(lo=tb[m[1]], hi=tb[m[2]], theta=m[3], J=m[0] / T, status="best found (local search), not exhaustive")
            print("local", A, ab, best[A], flush=True)
        for A in (3, 7, 15, 31, 127):
            kk = [i for i in range(len(fam)) if i + 2 <= A + 1]
            mp = R.best_mix(fam[kk, 0], R.slack(fam[kk, 1], fam[kk, 2], 0, 0, ab))
            row = dict(abar=ab, A=A, periodic=None if mp is None else mp[0] / T, optimal=best[A],
                       price=None if best[A] is None else best[A]["J"] / min(best[127]["J"], best[31]["J"], best[15]["J"]) - 1)
            if A in (7, 15):
                t_, o_ = (tabs7, o7) if A == 7 else (tabs15, o1)
                a1 = mixdict(t_, o_, full, A, ab, 2); row["algorithm1"] = a1; row["algorithm1_gap"] = a1["J"] / best[A]["J"] - 1
            out["rows"].append(row); print("price", ab, A, row["periodic"], best[A] and best[A]["J"], row["price"], row.get("algorithm1_gap"), flush=True)
        L.jdump("price.json", out)
    # sensitivity at the boundary: J*(A=7) against the budget, and against the convention
    out["boundary"] = [dict(abar=ab, J7=E.design(IS["full"], 7, ab)["J"], J15=E.design(IS["full"], 15, ab)["J"])
                       for ab in (0.125, 0.126, 0.127, 0.13, 0.135, 0.14, 0.15, 0.175, 0.2, 0.25)]
    out["convention"] = [dict(A=A, abar=0.125, conv=cv, J=(E.design(IS["full"], A, 0.125, cv) or {}).get("J")) for A in (7, 15) for cv in ("old", "P1", "P2", "P3")]
    L.jdump("price.json", out); del E
    E = L.Enum(0); fam0 = L.per_family(full, 15, 0).sum(2)
    for ab in (0.125, 0.25, 0.5):
        r = E.design(IS["full"], 15, ab); mp = R.best_mix(fam0[:, 0], R.slack(fam0[:, 1], fam0[:, 2], 0, 0, ab))
        out["d0"].append(dict(abar=ab, periodic=mp[0] / T, optimal=r, change=r["J"] / (mp[0] / T) - 1)); print("d0", ab, mp[0] / T, r["J"], flush=True)
    L.jdump("price.json", out)


def test():
    vids, keys, train, tst = R.setup(); te = F.Pack(vids, tst); tr = F.Pack(vids, train)
    D = json.load(open(F.RESULTS / "design.json", encoding="utf-8")); W = L.boot_W(len(te.lens)); out = dict(seed=F.SEED, nboot=L.NBOOT, rows=[])
    E = L.Enum(2)
    for d in (2, 0):
        for A, ab in L.CFG5:
            ds = D["designs"][f"d{d}|train|{A}|{ab}"]; o = L.mix_pc(te, ds); K = round(1 / ab)
            per = R.pc(te, (K, K), d).astype(float); fam = L.per_family(te, A, d); gd = D["guards"][f"d{d}|train|{A}|{ab}"]; g = L.guard_pc(te, gd)
            orc = L.mix_pc(te, D["designs"][f"d{d}|test|{A}|{ab}"])
            row = dict(d=d, A=A, abar=ab, train_J=ds["J"], periodic=dict(K=K, J=L.J(per, te), rate=L.rate(per)),
                       history=dict(J=L.J(o, te), rate=L.rate(o), lo=ds["lo"], hi=ds["hi"], theta=ds["theta"], vs_periodic=L.compare(o, per, te, W),
                                    vs_periodic_equal_rate=L.vs_family(o, fam, te, W), old_P1_rate=float((o[1].sum() + len(te.lens)) / te.T)),
                       guarded=dict(J=L.J(g, te), rate=L.rate(g), max_clip_rate=float((g[1] / np.maximum(g[2], 1)).max()), B=gd["B"], base=gd["base"], table=gd["table"],
                                    vs_periodic=L.compare(g, per, te, W), vs_history=L.compare(g, o, te, W), vs_periodic_equal_rate=L.vs_family(g, fam, te, W)),
                       oracle=dict(J=L.J(orc, te), rate=L.rate(orc)), oracle_gap=L.J(o, te) / L.J(orc, te) - 1)
            if d == 2:
                a1 = D["alg1"][f"d2|train|{A}|{ab}"]; oa = L.mix_pc(te, a1)
                row["algorithm1"] = dict(train_J=a1["J"], train_gap=a1["J"] / ds["J"] - 1, J=L.J(oa, te), rate=L.rate(oa), enum_minus_alg1=L.compare(o, oa, te, W), vs_periodic=L.compare(oa, per, te, W))
                for b in ("markov_raw", "markov_bc", "semi_markov"):
                    x = L.mix_pc(te, D["baselines"][f"{b}|{A}|{ab}"], 2); row[b] = dict(J=L.J(x, te), rate=L.rate(x), history_vs=L.compare(o, x, te, W))
                gt = D["baselines"][f"gate|{A}|{ab}"]
                if gt:
                    x = (1 - gt["theta"]) * gate_pc(vids, te, gt["tau_lo"], A + 1, 2) + gt["theta"] * gate_pc(vids, te, gt["tau_hi"], A + 1, 2); row["gate"] = dict(J=L.J(x, te), rate=L.rate(x))
                # sensitivity of the headline to the budget convention
                row["convention"] = {}
                for cv in ("old", "P1", "P2", "P3"):
                    r = E.design(IS["train"], A, ab, cv)
                    if r:
                        x = L.mix_pc(te, r); row["convention"][cv] = dict(J=L.J(x, te), rate=L.rate(x), gain=1 - L.J(x, te) / L.J(per, te))
            out["rows"].append(row)
            h, gg = row["history"], row["guarded"]
            print(d, A, ab, "per %.4f hist %.4f (a %.4f) gain %.3f %s | eq %.3f %s | guard %.4f (a %.4f, B %d) gain %.3f %s | oracle %.4f" % (
                row["periodic"]["J"], h["J"], h["rate"], h["vs_periodic"]["gain"], np.round(h["vs_periodic"]["gain_ci95"], 3), h["vs_periodic_equal_rate"]["gain"] or np.nan,
                np.round(h["vs_periodic_equal_rate"]["gain_ci95"], 3), gg["J"], gg["rate"], gg["B"], gg["vs_periodic"]["gain"], np.round(gg["vs_periodic"]["gain_ci95"], 3), row["oracle"]["J"]),
                {k: (round(row[k]["J"], 4), round(row[k]["rate"], 4)) for k in ("algorithm1", "markov_raw", "markov_bc", "semi_markov", "gate") if k in row}, flush=True)
            L.jdump("main.json", out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        dict(design=design, baselines=baselines, price=price, test=test)[s]()
