#!/usr/bin/env python3
"""
Q6: local (OAT +/-10 %) and global (Sobol) sensitivity of the rho-Hill model.
Run after / independently of dpp4_glp1_analysis.py:  python kode/sensitivity_analysis.py

IMPORTANT: parameter ranges for the global analysis are +/-50 % around the EXPLORATORY baseline.
They are NOT literature-derived yet; they will be replaced by literature-supported ranges (Phase 5).
Outputs are model-internal sensitivities, not physiological predictions.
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
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpp4_glp1_analysis import BASE, C, L_null, drho_dG, rho_of_G, rhs, equilibria_1d, FIG, RES, save  # noqa: E402

GRID = np.linspace(1e-3, 14, 4001)


def low_state_G(p):
    """Glucose of the lowest-G equilibrium (vectorised grid + one brentq)."""
    L = L_null(GRID, p)
    f = p["RG"] + p["rho"] * GRID ** p["n"] / (p["KR"] ** p["n"] + GRID ** p["n"]) - p["mu"] * GRID \
        - p["beta"] * L / (p["KL"] + L) * GRID
    i = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
    if len(i) == 0:
        return np.nan, 0
    k = i[0]
    g = brentq(lambda x: rhs(0, [L_null(x, p), x], p)[1], GRID[k], GRID[k + 1], xtol=1e-12)
    return g, len(i)


def folds(p):
    d = drho_dG(GRID, p)
    out = []
    for i in np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]:
        gs = brentq(lambda x: drho_dG(x, p), GRID[i], GRID[i + 1], xtol=1e-12)
        out.append(float(rho_of_G(gs, p)))
    return sorted(out)


def metrics(p):
    eq = equilibria_1d(p, 8001)
    Gs = [g for _, g in eq]
    fl = folds(p)
    return dict(G_low=Gs[0], G_high=Gs[-1] if len(Gs) == 3 else np.nan, n_eq=len(Gs),
                rho_SN1=fl[0] if len(fl) == 2 else np.nan, rho_SN2=fl[1] if len(fl) == 2 else np.nan)


def local_oat():
    names = ["alpha", "kD", "beta", "mu", "rho", "RG"]
    base = metrics(BASE)
    rows = []
    for nm in names:
        for sgn in (-0.1, +0.1):
            p = dict(BASE); p[nm] = BASE[nm] * (1 + sgn)
            m = metrics(p)
            rows.append(dict(param=nm, change=f"{sgn:+.0%}", **{k: m[k] for k in m},
                             **{f"pct_{k}": 100 * (m[k] - base[k]) / base[k] if np.isfinite(m[k]) else np.nan
                                for k in ("G_low", "G_high", "rho_SN1", "rho_SN2")}))
    df = pd.DataFrame(rows); df.to_csv(RES / "sensitivity_local_oat.csv", index=False)
    return df, base


def sobol(N=2048, seed=7, half_width=0.5):
    names = ["alpha", "KG", "delta", "kD", "RG", "mu", "beta", "KL", "rho", "KR"]
    k = len(names)
    sampler = qmc.Sobol(d=2 * k, scramble=True, seed=seed)
    AB = sampler.random(N)
    A, B = AB[:, :k], AB[:, k:]
    lo = np.array([BASE[n] * (1 - half_width) for n in names]); hi = np.array([BASE[n] * (1 + half_width) for n in names])
    sc = lambda U: lo + U * (hi - lo)

    def evaluate(U):
        out = np.zeros((len(U), 2))
        X = sc(U)
        for i, x in enumerate(X):
            p = dict(BASE); p.update(dict(zip(names, x)))
            g, n = low_state_G(p)
            out[i] = (g, 1.0 if n == 3 else 0.0)
        return out
    fA, fB = evaluate(A), evaluate(B)
    res = {}
    for j, label in enumerate(("G_low", "bistable")):
        yA, yB = fA[:, j], fB[:, j]
        ok = np.isfinite(yA) & np.isfinite(yB)
        var = np.var(np.concatenate([yA[ok], yB[ok]]))
        S1, ST = [], []
        for i in range(k):
            ABi = A.copy(); ABi[:, i] = B[:, i]
            fAB = evaluate(ABi)[:, j]
            m = ok & np.isfinite(fAB)
            S1.append(np.mean(yB[m] * (fAB[m] - yA[m])) / var)             # Saltelli 2010
            ST.append(0.5 * np.mean((yA[m] - fAB[m]) ** 2) / var)          # Jansen
        res[label] = (np.array(S1), np.array(ST), var)
    rows = []
    for i, n in enumerate(names):
        rows.append(dict(param=n, S1_Glow=res["G_low"][0][i], ST_Glow=res["G_low"][1][i],
                         S1_bistable=res["bistable"][0][i], ST_bistable=res["bistable"][1][i]))
    df = pd.DataFrame(rows); df.to_csv(RES / "sensitivity_sobol.csv", index=False)
    extra = dict(N=N, n_model_runs=N * (k + 2), half_width=half_width,
                 frac_bistable_A=float(fA[:, 1].mean()), mean_Glow=float(np.nanmean(fA[:, 0])),
                 sd_Glow=float(np.nanstd(fA[:, 0])), sum_S1_Glow=float(df.S1_Glow.sum()),
                 sum_S1_bistable=float(df.S1_bistable.sum()))
    return df, extra


def main():
    loc, base = local_oat()
    sob, extra = sobol()
    # ---- figure (local OAT only; the Sobol analysis of 'lowest equilibrium' is superseded, see sensitivity_revised.py)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw=dict(wspace=0.35))
    names = ["alpha", "kD", "beta", "mu", "rho", "RG"]
    lab = dict(alpha=r"$\alpha$", kD=r"$k_D$", beta=r"$\beta$", mu=r"$\mu$", rho=r"$\rho$", RG=r"$R_G$")
    y = np.arange(len(names))
    for ax, key, ttl in ((axs[0], "pct_G_low", r"$G^*_{low}$ (E1)"), (axs[1], "pct_G_high", r"$G^*_{high}$ (E3)")):
        for k_, nm in enumerate(names):
            d = loc[loc.param == nm]
            lo_, hi_ = d[d.change == "-10%"][key].values[0], d[d.change == "+10%"][key].values[0]
            ax.barh(k_ - 0.18, lo_, height=0.34, color=C["sky"], label="-10 %" if k_ == 0 else None)
            ax.barh(k_ + 0.18, hi_, height=0.34, color=C["orange"], label="+10 %" if k_ == 0 else None)
        ax.set_yticks(y); ax.set_yticklabels([lab[n] for n in names]); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("change in output (%)"); ax.set_title(ttl)
    axs[0].legend(frameon=False, fontsize=6, loc="lower left")
    for a_, s_ in zip(axs, "ab"):
        a_.text(-0.2, 1.06, f"({s_})", transform=a_.transAxes, fontweight="bold", fontsize=9)
    save(fig, "fig8_sensitivity_local")
    json.dump(dict(base=base, sobol=extra), open(RES / "sensitivity_summary.json", "w"), indent=1, default=float)
    pd.set_option("display.width", 220)
    print(loc[["param", "change", "pct_G_low", "pct_G_high", "pct_rho_SN1", "pct_rho_SN2", "n_eq"]].round(3).to_string(index=False))
    print(sob.round(3).to_string(index=False)); print(extra)


if __name__ == "__main__":
    main()
