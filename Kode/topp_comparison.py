#!/usr/bin/env python3
"""
Q7: equation-level comparison with a published model (Topp et al., J Theor Biol 2000;206:605-619).
Equations and parameter values are taken from the Physiome Model Repository CellML record of the model
(https://models.physiomeproject.org ... topp_promislow_devries_miura_finegood_2000.cellml; the record is flagged there as
'original unchecked version').  We therefore verify the structure the ORIGINAL abstract states (two stable fixed points separated
by a saddle) but do NOT claim to reproduce the paper's figures.

    dG/dt    = R0 - (EG0 + SI I) G
    dI/dt    = beta sigma G^2/(alpha + G^2) - k I
    dbeta/dt = (-d0 + r1 G - r2 G^2) beta
Parameters (CellML): R0=846, SI=0.72, EG0=1.44, alpha=2000, sigma=43.2, k=432, d0=0.06, r1=0.84e-3, r2=0.24e-5 (day, mg/dl, uU/ml).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpp4_glp1_analysis import C, save, RES

P = dict(R0=846.0, SI=0.72, EG0=1.44, alpha=2000.0, sigma=43.2, k=432.0, d0=0.06, r1=0.84e-3, r2=0.24e-5)
def rhs(t, y, p):
    G, I, b = y
    return [p["R0"] - (p["EG0"] + p["SI"] * I) * G, b * p["sigma"] * G**2 / (p["alpha"] + G**2) - p["k"] * I,
            (-p["d0"] + p["r1"] * G - p["r2"] * G**2) * b]
def jac(y, p):
    G, I, b = y
    return np.array([[-(p["EG0"] + p["SI"] * I), -p["SI"] * G, 0.0],
                     [b * p["sigma"] * 2 * p["alpha"] * G / (p["alpha"] + G**2) ** 2, -p["k"], p["sigma"] * G**2 / (p["alpha"] + G**2)],
                     [(p["r1"] - 2 * p["r2"] * G) * b, 0.0, -p["d0"] + p["r1"] * G - p["r2"] * G**2]])
def equilibria(p):
    out = [(p["R0"] / p["EG0"], 0.0, 0.0)]                           # beta = 0 (I = 0): diabetic state
    disc = p["r1"] ** 2 - 4 * p["r2"] * p["d0"]
    if disc >= 0:
        for G in sorted([(p["r1"] - np.sqrt(disc)) / (2 * p["r2"]), (p["r1"] + np.sqrt(disc)) / (2 * p["r2"])]):
            I = (p["R0"] / G - p["EG0"]) / p["SI"]
            if I > 0:
                b = I * p["k"] * (p["alpha"] + G**2) / (p["sigma"] * G**2); out.append((G, I, b))
    return out
rows = []
for y in sorted(equilibria(P), key=lambda e: e[0]):
    ev = np.linalg.eigvals(jac(y, P)); st = bool(np.all(ev.real < 0))
    rows.append(dict(G=y[0], I=y[1], beta=y[2], eig1=ev[0], eig2=ev[1], eig3=ev[2], stable=st,
                     residual=float(np.linalg.norm(rhs(0, y, P)))))
df = pd.DataFrame(rows); df["class"] = np.where(df.stable, "stable", "saddle (1 positive eigenvalue)")
df.to_csv(RES / "topp_equilibria.csv", index=False)
# fold in d0: nonzero-beta equilibria vanish when r1^2 = 4 r2 d0
d0_star = P["r1"] ** 2 / (4 * P["r2"])
cnt = lambda d0: len(equilibria(dict(P, d0=d0))) - 1
fold = dict(d0_star_analytic=d0_star, n_nonzero_beta_eq_below=cnt(d0_star * 0.98), n_nonzero_beta_eq_above=cnt(d0_star * 1.02),
            G_at_fold=P["r1"] / (2 * P["r2"]))
# simulations (bistability check)
sims = {}
for name, y0 in (("near-normal start", [110.0, 9.0, 100.0]), ("hyperglycaemic start", [400.0, 1.0, 20.0])):
    s = solve_ivp(rhs, (0, 1500), y0, args=(P,), method="LSODA", rtol=1e-9, atol=1e-11, dense_output=True)
    sims[name] = s; fold[f"final_G_{name}"] = float(s.y[0, -1]); fold[f"final_beta_{name}"] = float(s.y[2, -1])
json.dump(dict(fold=fold, source_caveat="parameters from Physiome CellML record flagged 'original unchecked version'"),
          open(RES / "topp_summary.json", "w"), indent=1, default=float)
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw=dict(wspace=0.35))
tt = np.linspace(0, 1500, 1500)
for (name, s), col in zip(sims.items(), (C["green"], C["red"])):
    y = s.sol(tt); axs[0].plot(tt, y[0], color=col, label=name); axs[1].plot(tt, y[2], color=col)
for G, ls in ((100, ":"), (250, "--"), (P["R0"] / P["EG0"], ":")):
    axs[0].axhline(G, color=C["grey"], ls=ls, lw=0.7)
axs[0].set_xlabel("time (days)"); axs[0].set_ylabel("glucose $G$ (mg/dl)"); axs[0].legend(frameon=False, fontsize=6)
axs[1].set_xlabel("time (days)"); axs[1].set_ylabel(r"$\beta$-cell mass $\beta$ (model units)")
for a, s_ in zip(axs, "ab"): a.text(-0.17, 1.05, f"({s_})", transform=a.transAxes, fontweight="bold", fontsize=9)
save(fig, "fig12_topp_bistability_check")
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False)); print(json.dumps(fold, indent=1))
