#!/usr/bin/env python3
"""
Q6 (final) + Q7 (baseline comparison) + published-result consistency check.

KEY RESULT (derived, verified numerically here): the equilibrium geometry of Eqs. (1)-(2) depends on only
EIGHT dimensionless groups
    A_L = alpha/(delta+kD),  K_G,  K_L,  r_G = R_G/mu,  r_rho = rho/mu,  b = beta/mu,  K_R,  n
because the L-nullcline is L = A_L G/(K_G+G) and, dividing the G-equation by mu,
    0 = r_G + r_rho H(G) - G - b L/(K_L+L) G.
Hence the literature-supported *time-scale* parameters (delta+kD, mu separately) do NOT constrain the multistability
geometry; they constrain transients and the effect of DPP4 inhibition (which changes A_L only).

Outputs: results/group_*.csv, results/qssa_comparison.csv, results/herman_consistency.json, figures fig10, fig11.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import ks_2samp, qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpp4_glp1_analysis import BASE, C, RES, equilibria_1d, jac, rhs, save, L_null, is_stable  # noqa: E402
from sensitivity_revised import analyse, sobol_boot, wilson  # noqa: E402

GROUPS = ["A_L", "KG", "KL", "r_G", "r_rho", "b", "KR"]       # n held fixed at 4 (not varied)
BASE_G = dict(A_L=BASE["alpha"] / (BASE["delta"] + BASE["kD"]), KG=BASE["KG"], KL=BASE["KL"],
              r_G=BASE["RG"] / BASE["mu"], r_rho=BASE["rho"] / BASE["mu"], b=BASE["beta"] / BASE["mu"], KR=BASE["KR"])


def to_params(g):
    """Map dimensionless groups to a parameter set with mu = 1, delta + kD = 1 (alpha = A_L)."""
    return dict(alpha=g["A_L"], KG=g["KG"], delta=0.4, kD=0.6, RG=g["r_G"], mu=1.0, beta=g["b"], KL=g["KL"],
                rho=g["r_rho"], KR=g["KR"], n=BASE["n"])


def check_group_invariance():
    """Equilibria (L*, G*) of the original parameter set and of the group-mapped set must coincide."""
    p0 = dict(BASE); p1 = to_params(BASE_G)
    e0 = np.array(equilibria_1d(p0)); e1 = np.array(equilibria_1d(p1))
    return float(np.abs(e0 - e1).max()), len(e0), len(e1)


def sample(U, scheme):
    b = np.array([BASE_G[k] for k in GROUPS], float)
    if scheme == "lin50": return b * (0.5 + U)
    if scheme == "lin20": return b * (0.8 + 0.4 * U)
    if scheme == "log2":  return b * 2.0 ** (2 * U - 1)
    raise ValueError(scheme)


def run(X):
    out = []
    for x in X:
        g = dict(zip(GROUPS, x)); p = to_params(g)
        out.append(analyse(p))
    return pd.DataFrame(out)


def herman_check():
    """Published-result consistency check (NOT a data fit).
    Herman 2006: >=80 % DPP-4 inhibition -> >=2-fold active GLP-1 after OGTT.
    Model: scale kD -> (1-i) kD at fixed alpha, delta, rho, ...; report fold change of L* on the healthy (low-G) branch
    and the fate of the high-glucose attractor, for DPP4 shares s_D = kD/(delta+kD) in the evidence range."""
    rows = []
    for sD in (0.625, 0.7, 0.8, 0.9):
        for inh in (0.5, 0.8, 0.9):
            tot = BASE["delta"] + BASE["kD"]                      # keep delta+kD = 0.8 (baseline) and vary the share
            kD0, d0 = sD * tot, (1 - sD) * tot
            p0 = dict(BASE, kD=kD0, delta=d0); p1 = dict(p0, kD=(1 - inh) * kD0)
            e0, e1 = equilibria_1d(p0), equilibria_1d(p1)
            rows.append(dict(DPP4_share=sD, inhibition=inh, n_eq_untreated=len(e0), n_eq_treated=len(e1),
                             L_low_untreated=e0[0][0], L_low_treated=e1[0][0], fold_L_low=e1[0][0] / e0[0][0],
                             G_low_untreated=e0[0][1], G_low_treated=e1[0][1],
                             G_high_untreated=(e0[-1][1] if len(e0) == 3 else np.nan),
                             high_state_eliminated=(len(e0) == 3 and len(e1) == 1)))
    df = pd.DataFrame(rows); df.to_csv(RES / "herman_consistency.csv", index=False)
    return df


def qssa_comparison():
    """Baseline approach from the modelling literature: quasi-steady-state reduction of the fast variable L.
    Compare the full 2-D model with the 1-D reduction for a glucose equation slowed by factor s (physiology: s<1)."""
    rows = []
    for s in (1.0, 0.3, 0.1, 0.05, 1 / 15):
        def full(t, y):
            f = rhs(t, y, BASE); return [f[0], s * f[1]]

        def red(t, y):
            L = L_null(y[0], BASE); f = rhs(t, [L, y[0]], BASE); return [s * f[1]]
        for G0 in (0.3, 1.0, 2.5, 5.0):
            L0 = 0.9     # deliberately off the slow manifold
            T = 40.0 / s
            tt = np.linspace(0, T, 2000)
            a = solve_ivp(full, (0, T), [L0, G0], method="LSODA", rtol=1e-9, atol=1e-11, t_eval=tt)
            b_ = solve_ivp(red, (0, T), [G0], method="LSODA", rtol=1e-9, atol=1e-11, t_eval=tt)
            err = np.abs(a.y[1] - b_.y[0])
            rows.append(dict(s=s, G0=G0, max_abs_err_G=err.max(), final_G_full=a.y[1, -1], final_G_qssa=b_.y[0, -1],
                             same_attractor=bool(abs(a.y[1, -1] - b_.y[0, -1]) < 1e-3)))
    df = pd.DataFrame(rows); df.to_csv(RES / "qssa_comparison.csv", index=False)
    return df


def main():
    R = {}
    dmax, n0, n1 = check_group_invariance()
    R["group_invariance_max_equilibrium_diff"] = dmax; R["n_eq"] = [n0, n1]
    # ---- robustness in group space
    N = 8192
    U = qmc.Sobol(d=len(GROUPS), scramble=True, seed=21).random(N)
    rows, store = [], {}
    for sch in ("lin20", "lin50", "log2"):
        X = sample(U, sch); df = run(X); store[sch] = (X, df)
        k = int((df.regime == "bistable").sum()); lo, hi = wilson(k, N)
        rows.append(dict(scheme=sch, N=N, P_bistable=k / N, ci_lo=lo, ci_hi=hi,
                         mono_low=float((df.regime == "monostable_low").mean()),
                         mono_high=float((df.regime == "monostable_high").mean()),
                         monotone=float((df.regime == "monotone").mean()), multi=float(df.regime.str.startswith("multi").mean())))
    pd.DataFrame(rows).to_csv(RES / "group_P_bistable.csv", index=False)
    # ---- MC filtering and Sobol(W) in group space (lin50)
    X, df = store["lin50"]; bist = (df.regime == "bistable").values
    ks = pd.DataFrame([(g, ks_2samp(X[bist, i], X[~bist, i]).statistic) for i, g in enumerate(GROUPS)],
                      columns=["group", "KS"]).sort_values("KS", ascending=False)
    ks.to_csv(RES / "group_MC_filtering_KS.csv", index=False)
    Ns = 2048; ABs = qmc.Sobol(d=2 * len(GROUPS), scramble=True, seed=9).random(Ns)
    A, B = ABs[:, :len(GROUPS)], ABs[:, len(GROUPS):]
    f = lambda Z: run(sample(Z, "lin50")).W.values
    yA, yB = f(A), f(B); yAB = np.zeros((Ns, len(GROUPS)))
    for i in range(len(GROUPS)):
        Zi = A.copy(); Zi[:, i] = B[:, i]; yAB[:, i] = f(Zi)
    s1, st, ci1, cit = sobol_boot(yA, yB, yAB)
    sob = pd.DataFrame(dict(group=GROUPS, S1=s1, S1_lo=ci1[0], S1_hi=ci1[1], ST=st, ST_lo=cit[0], ST_hi=cit[1]))
    sob.to_csv(RES / "group_sobol_W.csv", index=False)
    R["sobol_sum_S1"] = float(s1.sum()); R["frac_W_zero"] = float((np.r_[yA, yB] == 0).mean())
    # ---- fate of the high-glucose state under DPP4 inhibition in the group space (evidence-linked scenario)
    rng = np.random.default_rng(3)
    Xg = sample(rng.random((4000, len(GROUPS))), "lin20")          # +-20 % neighbourhood of baseline
    res = []
    for x in Xg:
        g = dict(zip(GROUPS, x)); p = to_params(g)
        a0 = analyse(p)
        sD = rng.uniform(0.625, 0.9); inh = 0.8                     # share >= 0.625 (Herman-derived bound); 0.9 is an exploratory cap
        g1 = dict(g); g1["A_L"] = g["A_L"] / (1 - sD * inh)         # kD -> (1-inh) kD  =>  total loss x (1 - sD*inh)
        a1 = analyse(to_params(g1))
        res.append(dict(bist0=a0["regime"] == "bistable", reg0=a0["regime"], reg1=a1["regime"]))
    rr = pd.DataFrame(res); rr.to_csv(RES / "group_inhibition_fate_lin20.csv", index=False)
    b0 = rr[rr.bist0]
    R["inhibition_fate_among_bistable_lin20"] = {k: float(v) for k, v in b0.reg1.value_counts(normalize=True).items()}
    R["n_bistable_lin20_baseline"] = int(len(b0))
    # ---- Herman consistency + QSSA baseline
    hc = herman_check(); qs = qssa_comparison()
    R["herman_80pct_rows"] = hc[hc.inhibition == 0.8][["DPP4_share", "fold_L_low", "high_state_eliminated"]].to_dict("records")
    R["qssa_max_err_by_s"] = qs.groupby("s").max_abs_err_G.max().to_dict()
    json.dump(R, open(RES / "group_space_summary.json", "w"), indent=1, default=float)
    # ---- figure 10: robustness in group space
    lab = dict(A_L=r"$A_L=\alpha/(\delta{+}k_D)$", KG=r"$K_G$", KL=r"$K_L$", r_G=r"$R_G/\mu$", r_rho=r"$\rho/\mu$", b=r"$\beta/\mu$", KR=r"$K_R$")
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.7), gridspec_kw=dict(wspace=0.75))
    ax = axs[0]; pb = pd.DataFrame(rows); names = {"lin20": "±20 % lin.", "lin50": "±50 % lin.", "log2": "×/÷2 log"}
    y = np.arange(len(pb)); ax.barh(y, pb.P_bistable, xerr=[pb.P_bistable - pb.ci_lo, pb.ci_hi - pb.P_bistable], color=C["sky"], ecolor="k", capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([names[s] for s in pb.scheme]); ax.invert_yaxis(); ax.set_xlabel(r"$P$(bistable)")
    ax = axs[1]; k_ = ks.sort_values("KS"); ax.barh(np.arange(len(k_)), k_.KS, color=C["orange"])
    ax.set_yticks(np.arange(len(k_))); ax.set_yticklabels([lab[g] for g in k_.group]); ax.set_xlabel("KS distance (bistable vs not)")
    ax = axs[2]; s_ = sob.sort_values("ST"); yy = np.arange(len(s_))
    ax.barh(yy - 0.18, s_.S1, height=0.34, color=C["blue"], xerr=[s_.S1 - s_.S1_lo, s_.S1_hi - s_.S1], ecolor="k", capsize=1.5, label=r"$S_1$")
    ax.barh(yy + 0.18, s_.ST, height=0.34, color=C["red"], xerr=[s_.ST - s_.ST_lo, s_.ST_hi - s_.ST], ecolor="k", capsize=1.5, label=r"$S_T$")
    ax.set_yticks(yy); ax.set_yticklabels([lab[g] for g in s_.group]); ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.set_xlabel("Sobol index of $W$ (95 % CI)")
    for a, s in zip(axs, "abc"):
        a.text(-0.55, 1.05, f"({s})", transform=a.transAxes, fontweight="bold", fontsize=9)
    save(fig, "fig10_group_space_robustness")
    # ---- figure 11: QSSA baseline and DPP4-inhibition scenario
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
    ax = axs[0]
    for G0, mk in zip((0.3, 1.0, 2.5, 5.0), "osv^"):
        d = qs[qs.G0 == G0].sort_values("s"); ax.loglog(d.s, np.maximum(d.max_abs_err_G, 1e-12), marker=mk, ms=4, label=f"$G(0)={G0}$")
    ax.set_xlabel(r"glucose time-scale factor $s$ (physiology: $s\ll 1$)"); ax.set_ylabel(r"max $|G_{full}-G_{QSSA}|$"); ax.legend(frameon=False, fontsize=6)
    ax.axvline(1 / 15, color=C["grey"], ls=":", lw=0.8)
    ax = axs[1]
    kdv = np.linspace(0.02, 1.2, 240); G_lo, G_hi = [], []
    for kd in kdv:
        e = equilibria_1d(dict(BASE, kD=kd), 8001)
        G_lo.append(e[0][1] if (len(e) == 3 or kd < 0.6) else np.nan)         # healthy (low-G) branch
        G_hi.append(e[-1][1] if (len(e) == 3 or kd > 0.6) else np.nan)        # high-G branch
    ax.plot(kdv, G_lo, "k"); ax.plot(kdv, G_hi, "k")
    ax.axvline(0.5, color=C["grey"], ls="--", lw=0.8); ax.axvline(0.1, color=C["green"], ls="--", lw=0.8)
    ax.set_ylim(0, 5.6); ax.text(0.52, 5.0, "baseline $k_D$", fontsize=6.5); ax.text(0.12, 1.6, "80 % DPP4\ninhibition\n(share 0.625)", fontsize=6.5, color=C["green"])
    ax.set_xlabel(r"$k_D$"); ax.set_ylabel(r"stable equilibrium $G^*$ ($\rho=8$)")
    for a, s in zip(axs, "ab"):
        a.text(-0.14, 1.05, f"({s})", transform=a.transAxes, fontweight="bold", fontsize=9)
    save(fig, "fig11_qssa_and_inhibition")
    pd.set_option("display.width", 220)
    print(json.dumps(R, indent=1, default=float)); print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(ks.round(3).to_string(index=False)); print(sob.round(3).to_string(index=False)); print(hc.round(3).to_string(index=False))
    print(qs.groupby("s")[["max_abs_err_G"]].max().round(5)); print(qs.same_attractor.mean())


if __name__ == "__main__":
    main()
