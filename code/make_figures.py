#!/usr/bin/env python3
"""Figures of the paper from results/*.json.  Output folder: AOII_FIG (default repo/figures)."""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fasteval as F

OUT = Path(os.environ.get("AOII_FIG", F.REPO / "figures")); OUT.mkdir(parents=True, exist_ok=True)
J = lambda n: json.load(open(F.RESULTS / f"{n}.json", encoding="utf-8"))
BLUE, ORANGE, AQUA, YELLOW, INK, MUTE = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTE, "axes.linewidth": 0.6, "xtick.color": MUTE, "ytick.color": MUTE, "axes.labelcolor": INK, "text.color": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                     "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.grid": True, "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


def frontier():
    c = J("equal_rate")["curve_A15"]; x = np.array(c["rate"], float); fig, ax = plt.subplots(figsize=(3.45, 2.15))
    for k, lab, col, ls in (("history", "history-threshold", BLUE, "-"), ("periodic", "periodic", ORANGE, "--"), ("markov", "Markov", AQUA, "-."), ("semi_markov", "semi-Markov", YELLOW, ":")):
        y = np.array([np.nan if v is None else v for v in c[k]], float); ax.plot(x, y, ls, color=col, label=lab)
    for b in (0.125, 0.25, 0.5):
        ax.axvline(b, color="#bdbdbd", lw=0.6, zorder=0)
    ax.set_xlabel("realised update rate (updates per slot)"); ax.set_ylabel("mean AoII (slots)"); ax.set_xlim(0.07, 0.52); ax.set_ylim(0.055, 0.2); ax.legend(handlelength=2.6); save(fig, "fig_frontier")


def runs():
    R = [r for r in J("run_lengths")["rows"] if r["A"] == 15 and r["abar"] == 0.125]; fig, ax = plt.subplots(figsize=(3.45, 2.15)); Ns = np.arange(1, 7)
    st = {"periodic": [(ORANGE, "s", "--")], "history": [(BLUE, "o", "-"), (AQUA, "^", "-.")]}
    for r in [r for r in R if r["policy"] == "periodic"] + [r for r in R if r["policy"] == "history"]:
        col, mk, ls = st[r["policy"]].pop(0); K, a = r["K"], (r["table"][0], r["table"][3]); kap, kp = max(a), min(a)
        bd = [F.run_bound(K, kap, kp, N, 2) for N in Ns]; t = r["table"]
        lab = "periodic 8" if r["policy"] == "periodic" else f"({t[0]},{t[1]},{t[2]}|{t[3]},{t[4]},{t[5]})"
        n = [int(k) for k in r["longest"] if int(k) <= 6]; dx = {ORANGE: -0.07, BLUE: 0.0, AQUA: 0.07}[col]; ax.plot(Ns, bd, ls, color=col, marker=mk, ms=0, label=lab)
        ax.plot(np.array(n) + dx, [r["longest"][str(k)] for k in n], mk, color=col, ms=5, mec="white", mew=0.6)
    ax.set_xlabel("transitions $N$ inside the run"); ax.set_ylabel("longest run (slots)"); ax.set_ylim(0, 52); ax.set_xticks(Ns); h, l = ax.get_legend_handles_labels(); [q.set_markersize(5) for q in h]; ax.legend(h, l, loc="upper left", handlelength=3.2); [q.set_markersize(0) for q in ax.get_lines() if len(q.get_xdata()) == 6 and q.get_linestyle() != "None"]; save(fig, "fig_runs")


def price():
    b = J("price")["boundary"]; x = [r["abar"] for r in b]; y = [100 * (r["J7"] / r["J15"] - 1) for r in b]; fig, ax = plt.subplots(figsize=(3.45, 1.75))
    ax.axvspan(0.11, 0.125, color="#ededed", lw=0); ax.text(0.1175, 20, "infeasible\nfor $A=7$", ha="center", va="center", fontsize=7, rotation=90, color=MUTE)
    ax.plot(x, y, "-o", color=BLUE, ms=4.5, mec="white", mew=0.6); ax.annotate(f"{y[0]:.0f} %", (x[0], y[0]), xytext=(5, -2), textcoords="offset points", fontsize=7.5); i = x.index(0.13); ax.annotate(f"{y[i]:.0f} %", (x[i], y[i]), xytext=(5, 2), textcoords="offset points", fontsize=7.5)
    ax.set_xlim(0.11, 0.255); ax.set_ylim(-1.5, 41); ax.set_xlabel(r"update budget $\bar a$"); ax.set_ylabel("price of $A=7$ (%)"); save(fig, "fig_price")


def delay():
    S = J("delay")["sensitivity"]; fig, ax = plt.subplots(figsize=(3.45, 1.9)); ax.axhline(0, color=MUTE, lw=0.7)
    for ab, col, mk, dx in ((0.125, BLUE, "o", -0.06), (0.25, ORANGE, "s", 0.06)):
        r = [next(q for q in S if q["A"] == 15 and q["abar"] == ab and q["d"] == d)["vs_periodic"] for d in (2, 3, 4)]; y = np.array([100 * q["gain"] for q in r]); lo = np.array([100 * q["gain_ci95"][0] for q in r]); hi = np.array([100 * q["gain_ci95"][1] for q in r])
        ax.errorbar(np.array([2, 3, 4]) + dx, y, yerr=[y - lo, hi - y], fmt=mk + "-", color=col, ms=5, mec="white", mew=0.6, capsize=2.5, elinewidth=0.9, lw=1.4, label=rf"$\bar a={ab}$")
    ax.set_xticks([2, 3, 4]); ax.set_xlim(1.7, 4.3); ax.set_xlabel("delay $d$ (slots)"); ax.set_ylabel("reduction (%)"); ax.legend(loc="upper right"); save(fig, "fig_delay")


def sojourns():
    c = J("workload")["ccdf"]; fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.1), sharey=True)
    for a, k, col in zip(ax, ("events", "silences"), (BLUE, BLUE)):
        x = np.array(c[k]["x"]); p = 1 / c[k]["mean"]; a.loglog(x, np.maximum(c[k]["y"], 1e-5), "-", color=col, label="measured"); a.loglog(x, np.maximum((1 - p) ** (x - 1), 1e-5), "--", color=ORANGE, label="geometric, same mean"); a.set_ylim(2e-4, 1.2); a.set_xlabel(f"length of {k} (slots)"); a.legend(loc="lower left")
    ax[0].set_ylabel("fraction at least as long"); save(fig, "fig_sojourns")


def timing():
    """Example path: source, display, updates with their deliveries, AoII and lagged AoII.  d = 2, table (2,2,5|2,6,9)."""
    d, tab = 2, {(0, 1): 2, (0, 2): 2, (0, 3): 5, (1, 1): 2, (1, 2): 6, (1, 3): 9}; T = 26
    X = np.zeros(T, int); X[5:13] = 1; X[15:16] = 1; X[18:] = 1
    ups = []; u = 0; pb, c = -1, 0
    while u < T:
        ups.append(u); b = int(X[u]); c = min(c + 1, 3) if b == pb else 1; pb = b; u += tab[(b, c)]
    H = np.zeros(T, int)
    for u in ups:
        H[u + d:] = X[u] if u + d < T else H[u + d:]
    ref = np.concatenate((np.zeros(d, int), X[:-d])); A = np.zeros(T, int); L = np.zeros(T, int); a = l = 0
    for t in range(T):
        a = a + 1 if H[t] != X[t] else 0; l = l + 1 if H[t] != ref[t] else 0; A[t], L[t] = a, l
    e = int(np.argmax(A)); s = e - A[e] + 1; tr = [t for t in range(T) if X[t] != (X[t - 1] if t else 0)]; N = sum(s - d < t <= e for t in tr)
    fig, ax = plt.subplots(figsize=(3.45, 1.85)); ax.set_xlim(-0.2, T); ax.set_ylim(-2.35, 3.55); ax.grid(False); ax.axvspan(s, e + 1, color="#f0f0f0", lw=0, zorder=0)
    edge = np.arange(T + 1)
    for y0, v, col in ((2.35, X, INK), (0.65, H, BLUE)):
        ax.step(edge, y0 + 0.6 * np.append(v, v[-1]), where="post", color=col, lw=1.3)
    for u in ups:
        ax.plot([u + 0.5], [2.1], marker="|", ms=5, color=ORANGE, mew=1.2)
        if u + d < T:
            ax.annotate("", (u + d + 0.1, 1.42), (u + 0.5, 2.02), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=5))
    for y, v, col in ((-0.2, A, INK), (-1.0, L, MUTE)):
        for t in range(T):
            ax.text(t + 0.5, y, str(v[t]), ha="center", va="center", fontsize=6.3, color=col, fontweight="bold" if v[t] else "normal")
    ax.text((s + e + 1) / 2, 3.28, f"run: $n={A[e]}$, $N={N}$", ha="center", va="center", fontsize=7)
    ax.set_yticks([2.65, 2.02, 0.95, -0.2, -1.0]); ax.set_yticklabels(["$X_t$", "updates", r"$\widehat{X}_t$", "$A_t$", r"$A_t^{\mathrm{lag}}$"], fontsize=7.5); ax.tick_params(axis="y", length=0)
    ax.set_xticks(np.arange(0, T, 5) + 0.5); ax.set_xticklabels(np.arange(0, T, 5)); ax.set_xlabel("slot $t$"); ax.spines["left"].set_visible(False); save(fig, "fig_timing"); print("timing", ups, "run", s, e, A[e], "N", N, "max lag", L.max())


for f in (timing, frontier, runs, price, delay, sojourns):
    f()
print(sorted(p.name for p in OUT.glob("fig_*.pdf")))
