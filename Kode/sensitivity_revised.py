#!/usr/bin/env python3
"""
Revised global robustness analysis (supersedes the Sobol section of sensitivity_analysis.py).

Problems found in the first version (documented in docs/sobol_audit.md):
  (1) equilibrium search grid was truncated at G = 14, but G* can reach (R_G+rho)/mu ~ 70 when mu is low
      -> high-glucose equilibria were missed and 'bistable' was under-counted;
  (2) the output 'G of lowest equilibrium' switches branch discontinuously when the low branch disappears,
      so classical Sobol indices on it are not interpretable;
  (3) 'bistable' is a binary indicator: Sobol indices of a Bernoulli variable are legal but describe
      probability of a regime, are noisy, and were estimated with N too small and no confidence intervals.

Revised approach (all outputs are model-internal; ranges are EXPLORATORY, not physiological):
  A. exact regime classification from the closed form rho(G): counting solutions of rho(G)=rho0 using the
     critical points of rho(G) (no root-grid resolution problem);
  B. P(bistable) with Wilson CIs under several sampling schemes (robustness to the sampling assumption);
  C. Monte-Carlo filtering / regional sensitivity (Kolmogorov-Smirnov) for the discontinuous regime output;
  D. Sobol indices (with bootstrap CIs) ONLY for a continuous, everywhere-defined output:
     hysteresis width W = rho_max - rho_min (0 if no fold pair);
  E. PRCC of the bistability margin m inside the bistable subset.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import ks_2samp, qmc, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpp4_glp1_analysis import BASE, C, FIG, RES, drho_dG, rho_of_G, save  # noqa: E402
from sensitivity_analysis import low_state_G  # old method, kept only to quantify its bias  # noqa: E402

NAMES = ["alpha", "KG", "delta", "kD", "RG", "mu", "beta", "KL", "rho", "KR"]
LOGG = np.logspace(-3, 2, 6001)          # covers G up to 100 (old grid stopped at 14)


def analyse(p, rho0=None):
    """Critical points of rho(G), regime, hysteresis width, margin."""
    rho0 = p["rho"] if rho0 is None else rho0
    d = drho_dG(LOGG, p)
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    crit = []
    for i in idx:
        g = brentq(lambda x: drho_dG(x, p), LOGG[i], LOGG[i + 1], xtol=1e-12)
        crit.append((g, float(rho_of_G(g, p)), "max" if d[i] > 0 else "min"))
    vals = [-np.inf] + [c[1] for c in crit] + [np.inf]
    n_eq = sum(1 for a, b in zip(vals[:-1], vals[1:]) if min(a, b) < rho0 < max(a, b))
    W, m = 0.0, np.nan
    for a, b in zip(crit[:-1], crit[1:]):
        if a[2] == "max" and b[2] == "min" and a[1] > b[1]:
            W = a[1] - b[1]; m = min(rho0 - b[1], a[1] - rho0); break
    if n_eq == 1:
        regime = "monostable" + ("_low" if (crit and crit[0][2] == "max" and rho0 < min(c[1] for c in crit)) else "_high" if crit and rho0 > max(c[1] for c in crit) else "")
        if not crit:
            regime = "monotone"
    else:
        regime = "bistable" if n_eq == 3 else f"multi{n_eq}"
    return dict(n_eq=n_eq, regime=regime, W=W, m=m, n_crit=len(crit))


def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def draw(U, scheme):
    b = np.array([BASE[n] for n in NAMES], float)
    if scheme == "lin50":     X = b * (0.5 + U)
    elif scheme == "lin20":   X = b * (0.8 + 0.4 * U)
    elif scheme == "log2":    X = b * 2.0 ** (2 * U - 1)
    elif scheme == "lin50_rho_fixed":
        X = b * (0.5 + U); X[:, NAMES.index("rho")] = BASE["rho"]
    else: raise ValueError(scheme)
    return X


def run_samples(X):
    out = []
    for x in X:
        p = dict(BASE); p.update(dict(zip(NAMES, x)))
        out.append(analyse(p))
    return pd.DataFrame(out)


def sobol_boot(yA, yB, yAB, nboot=200, seed=0):
    k = yAB.shape[1]; N = len(yA); rng = np.random.default_rng(seed)

    def est(ix):
        a, b, ab = yA[ix], yB[ix], yAB[ix]
        v = np.var(np.concatenate([a, b]))
        s1 = np.array([np.mean(b * (ab[:, i] - a)) / v for i in range(k)])
        st = np.array([0.5 * np.mean((a - ab[:, i]) ** 2) / v for i in range(k)])
        return s1, st
    s1, st = est(np.arange(N))
    bs = np.array([np.concatenate(est(rng.integers(0, N, N))) for _ in range(nboot)])
    ci1 = np.percentile(bs[:, :k], [2.5, 97.5], axis=0); cit = np.percentile(bs[:, k:], [2.5, 97.5], axis=0)
    return s1, st, ci1, cit


def prcc(X, y):
    R = np.apply_along_axis(rankdata, 0, X); ry = rankdata(y); out = []
    for i in range(X.shape[1]):
        others = np.delete(R, i, axis=1); A = np.c_[np.ones(len(ry)), others]
        res_x = R[:, i] - A @ np.linalg.lstsq(A, R[:, i], rcond=None)[0]
        res_y = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
        out.append(np.corrcoef(res_x, res_y)[0, 1])
    return np.array(out)


def main():
    # sanity: baseline
    print("baseline:", analyse(dict(BASE)))
    N = 8192
    U = qmc.Sobol(d=10, scramble=True, seed=11).random(N)
    rows, samples = [], {}
    for sch in ("lin50", "lin20", "log2", "lin50_rho_fixed"):
        X = draw(U, sch); df = run_samples(X); samples[sch] = (X, df)
        k = int((df.regime == "bistable").sum()); lo, hi = wilson(k, N)
        rows.append(dict(scheme=sch, N=N, P_bistable=k / N, ci_lo=lo, ci_hi=hi,
                         frac_monostable_low=float((df.regime == "monostable_low").mean()),
                         frac_monostable_high=float((df.regime == "monostable_high").mean()),
                         frac_monotone=float((df.regime == "monotone").mean()),
                         frac_multi=float(df.regime.str.startswith("multi").mean()),
                         median_W_given_bistable=float(df.W[df.regime == "bistable"].median())))
    # bias of the OLD counting method on the SAME lin50 sample (first 2048 points)
    X, df = samples["lin50"]
    n_old = 2048
    old = []
    for x in X[:n_old]:
        p = dict(BASE); p.update(dict(zip(NAMES, x))); old.append(low_state_G(p)[1] == 3)
    new = (df.regime[:n_old] == "bistable").values
    old = np.array(old)
    rows[0]["P_bistable_OLD_method_same_samples"] = float(old.mean())
    rows[0]["P_bistable_NEW_method_same_samples"] = float(new.mean())
    # why: samples whose highest equilibrium would lie beyond G=14
    Gmax = (X[:n_old, NAMES.index("RG")] + X[:n_old, NAMES.index("rho")]) / X[:n_old, NAMES.index("mu")]
    audit = dict(old_P=float(old.mean()), new_P=float(new.mean()),
                 n_disagree=int((old != new).sum()),
                 frac_samples_with_Gmax_bound_gt_14=float((Gmax > 14).mean()),
                 frac_disagree_among_Gmax_gt_14=float((old != new)[Gmax > 14].mean()))
    pb = pd.DataFrame(rows); pb.to_csv(RES / "sensitivity_v2_P_bistable.csv", index=False)

    # ---- Monte Carlo filtering (regional sensitivity) on lin50
    b = (df.regime == "bistable").values
    ks = [(n, ks_2samp(X[b, i], X[~b, i]).statistic) for i, n in enumerate(NAMES)]
    ksdf = pd.DataFrame(ks, columns=["param", "KS_stat"]).sort_values("KS_stat", ascending=False)
    ksdf.to_csv(RES / "sensitivity_v2_MC_filtering_KS.csv", index=False)
    # also: conditional medians of parameters
    cond = pd.DataFrame({n: [np.median(X[b, i]) / BASE[n], np.median(X[~b, i]) / BASE[n]] for i, n in enumerate(NAMES)},
                        index=["median_ratio_bistable", "median_ratio_not_bistable"]).T
    cond.to_csv(RES / "sensitivity_v2_conditional_medians.csv")

    # ---- PRCC of margin m inside the bistable subset
    sel = b & np.isfinite(df.m.values)
    pr = prcc(X[sel], df.m.values[sel])
    prdf = pd.DataFrame(dict(param=NAMES, PRCC_margin=pr)).sort_values("PRCC_margin", key=np.abs, ascending=False)
    prdf.to_csv(RES / "sensitivity_v2_PRCC_margin.csv", index=False)

    # ---- Sobol on continuous output W (hysteresis width), lin50, bootstrap CIs
    Ns = 2048
    ABs = qmc.Sobol(d=20, scramble=True, seed=5).random(Ns)
    A, B = ABs[:, :10], ABs[:, 10:]
    f = lambda Z: run_samples(draw(Z, "lin50")).W.values
    yA, yB = f(A), f(B)
    yAB = np.zeros((Ns, 10))
    for i in range(10):
        Zi = A.copy(); Zi[:, i] = B[:, i]; yAB[:, i] = f(Zi)
    s1, st, ci1, cit = sobol_boot(yA, yB, yAB)
    sob = pd.DataFrame(dict(param=NAMES, S1_W=s1, S1_lo=ci1[0], S1_hi=ci1[1], ST_W=st, ST_lo=cit[0], ST_hi=cit[1]))
    sob.to_csv(RES / "sensitivity_v2_sobol_W.csv", index=False)
    extra = dict(N_sobol=Ns, runs=Ns * 12, frac_W_zero=float((np.r_[yA, yB] == 0).mean()), sum_S1=float(s1.sum()),
                 audit_old_vs_new=audit)

    # ---- Figure
    lab = dict(alpha=r"$\alpha$", kD=r"$k_D$", beta=r"$\beta$", mu=r"$\mu$", rho=r"$\rho$", RG=r"$R_G$", KG=r"$K_G$",
               delta=r"$\delta$", KL=r"$K_L$", KR=r"$K_R$")
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.8), gridspec_kw=dict(wspace=0.6))
    ax = axs[0]
    names = {"lin50": "±50 % lin.", "lin20": "±20 % lin.", "log2": "×/÷2 log", "lin50_rho_fixed": "±50 %, ρ fixed"}
    y = np.arange(len(pb))
    ax.barh(y, pb.P_bistable, xerr=[pb.P_bistable - pb.ci_lo, pb.ci_hi - pb.P_bistable], color=C["sky"], ecolor="k", capsize=2)
    ax.plot([audit["old_P"]], [0 - 0.42], marker="v", color=C["red"], ls="", ms=5, label="old counting, first 2048 pts")
    ax.set_yticks(y); ax.set_yticklabels([names[s] for s in pb.scheme]); ax.invert_yaxis()
    ax.set_xlabel(r"$P$(bistable at sampled $\rho$)"); ax.legend(frameon=False, fontsize=5.5, loc="upper right", bbox_to_anchor=(1.0, 1.12))
    ax = axs[1]
    k_ = ksdf.sort_values("KS_stat"); ax.barh(np.arange(len(k_)), k_.KS_stat, color=C["orange"])
    ax.set_yticks(np.arange(len(k_))); ax.set_yticklabels([lab[n] for n in k_.param]); ax.set_xlabel("KS distance (bistable vs not)")
    ax = axs[2]
    s_ = sob.sort_values("ST_W"); yy = np.arange(len(s_))
    ax.barh(yy - 0.18, s_.S1_W, height=0.34, color=C["blue"], xerr=[s_.S1_W - s_.S1_lo, s_.S1_hi - s_.S1_W], ecolor="k", capsize=1.5, label=r"$S_1$")
    ax.barh(yy + 0.18, s_.ST_W, height=0.34, color=C["red"], xerr=[s_.ST_W - s_.ST_lo, s_.ST_hi - s_.ST_W], ecolor="k", capsize=1.5, label=r"$S_T$")
    ax.set_yticks(yy); ax.set_yticklabels([lab[n] for n in s_.param]); ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.set_xlabel("Sobol index (95 % bootstrap CI)"); ax.set_title(r"output: hysteresis width $W$", fontsize=7)
    for a, s in zip(axs, "abc"):
        a.text(-0.35, 1.05, f"({s})", transform=a.transAxes, fontweight="bold", fontsize=9)
    save(fig, "fig9_sensitivity_revised")
    json.dump(extra, open(RES / "sensitivity_v2_summary.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(pb.round(4).to_string(index=False)); print(json.dumps(extra, indent=1))
    print(ksdf.round(3).to_string(index=False)); print(prdf.round(3).to_string(index=False)); print(sob.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
