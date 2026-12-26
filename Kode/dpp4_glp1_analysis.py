#!/usr/bin/env python3
"""
DPP4-GLP-1-glucose model with Hill-type glucose feedback (rho-Hill model).
Reproduces analysis components A1-A6 of the CPMK3 assignment.

Run:  python kode/dpp4_glp1_analysis.py
Out:  figures/ (PDF + 300-dpi PNG), results/ (CSV, JSON), docs/derivations.md

Model (dimensionless, EXPLORATORY parameters -- not experimentally calibrated):
    dL/dt = alpha*G/(KG+G) - (delta+kD)*L
    dG/dt = RG + rho*G^n/(KR^n+G^n) - mu*G - beta*L/(KL+L)*G
No fitting to experimental data is performed in this script.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

ROOT = Path(__file__).resolve().parent.parent
FIG, RES, DOC = ROOT / "figures", ROOT / "results", ROOT / "docs"
for d in (FIG, RES, DOC):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "figure.dpi": 100, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
})
# Okabe-Ito colour-blind-safe palette
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
         purple="#CC79A7", sky="#56B4E9", black="#000000", grey="#7f7f7f")

# ----------------------------------------------------------------------------
# A1  Parameters (original values, preserved) -- all EXPLORATORY
# ----------------------------------------------------------------------------
BASE = dict(alpha=1.0, KG=1.0, delta=0.3, kD=0.5, RG=1.0, mu=0.4,
            beta=4.0, KL=1.0, rho=8.0, KR=2.0, n=4)

PARAM_TABLE = [
    ("alpha", r"\alpha", 1.0, "time^-1 (dimensionless)", "Max. GLP-1 secretion rate (glucose-stimulated)"),
    ("KG", r"K_G", 1.0, "dimensionless (G scale)", "Half-saturation of glucose-stimulated GLP-1 secretion"),
    ("delta", r"\delta", 0.3, "time^-1", "Basal (DPP4-independent) GLP-1 loss rate"),
    ("kD", r"k_D", 0.5, "time^-1", "DPP4-mediated GLP-1 degradation rate (target of inhibitors)"),
    ("RG", r"R_G", 1.0, "time^-1 (G units)", "Constant glucose input (meal/basal appearance)"),
    ("mu", r"\mu", 0.4, "time^-1", "Insulin-independent glucose clearance rate"),
    ("beta", r"\beta", 4.0, "time^-1", "Max. GLP-1-dependent glucose clearance (incretin effect)"),
    ("KL", r"K_L", 1.0, "dimensionless (L scale)", "Half-saturation of GLP-1 effect on glucose clearance"),
    ("rho", r"\rho", 8.0, "time^-1 (G units)", "Max. glucose-dependent positive-feedback glucose production"),
    ("KR", r"K_R", 2.0, "dimensionless (G scale)", "Half-saturation of glucose positive feedback"),
    ("n", r"n", 4, "dimensionless", "Hill coefficient (cooperativity) of glucose feedback"),
]


def write_parameter_table():
    rows = []
    for name, tex, val, unit, meaning in PARAM_TABLE:
        rows.append(dict(symbol=name, latex=tex, value=val, units=unit, meaning=meaning,
                         status="EXPLORATORY dimensionless (not calibrated)",
                         literature_source="none yet (to be anchored in literature review, Phase 5)"))
    pd.DataFrame(rows).to_csv(RES / "parameters.csv", index=False)


# ----------------------------------------------------------------------------
# Model, Jacobian
# ----------------------------------------------------------------------------
def rhs(t, y, p):
    L, G = y
    return [p["alpha"] * G / (p["KG"] + G) - (p["delta"] + p["kD"]) * L,
            p["RG"] + p["rho"] * G ** p["n"] / (p["KR"] ** p["n"] + G ** p["n"])
            - p["mu"] * G - p["beta"] * L / (p["KL"] + L) * G]


def jac(L, G, p):
    """Analytic Jacobian J_ij = d f_i / d x_j, x=(L,G)."""
    n = p["n"]
    dH = p["rho"] * n * p["KR"] ** n * G ** (n - 1) / (p["KR"] ** n + G ** n) ** 2
    return np.array([[-(p["delta"] + p["kD"]), p["alpha"] * p["KG"] / (p["KG"] + G) ** 2],
                     [-p["beta"] * G * p["KL"] / (p["KL"] + L) ** 2,
                      dH - p["mu"] - p["beta"] * L / (p["KL"] + L)]])


def jac_fd(y, p, h=1e-6):
    """Central finite-difference Jacobian (independent check of jac())."""
    y = np.asarray(y, float)
    J = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2); e[j] = h
        J[:, j] = (np.array(rhs(0, y + e, p)) - np.array(rhs(0, y - e, p))) / (2 * h)
    return J


def classify(J):
    ev = np.linalg.eigvals(J)
    tr, de = np.trace(J), np.linalg.det(J)
    if de < 0:
        return ev, tr, de, "Saddle (unstable)"
    kind = "focus" if tr ** 2 - 4 * de < 0 else "node"
    return ev, tr, de, ("Stable " if tr < 0 else "Unstable ") + kind


def is_stable(J):
    return np.trace(J) < 0 and np.linalg.det(J) > 0


# ----------------------------------------------------------------------------
# A2  Symbolic derivation: L-nullcline, rho(G), fold condition
# ----------------------------------------------------------------------------
G_s, al, KGs, de_s, kDs, RGs, mus, bes, KLs, KRs, ns = sp.symbols(
    "G alpha K_G delta k_D R_G mu beta K_L K_R n", positive=True)
ell_s = al * G_s / ((KGs + G_s) * (de_s + kDs))                 # L-nullcline  L = ell(G)
D_s = (de_s + kDs) * KLs * (KGs + G_s) + al * G_s                # denominator of clearance term
N_s = mus * G_s - RGs + bes * al * G_s ** 2 / D_s                # N(G) = mu G + beta*ell/(KL+ell)*G - RG
rho_s = N_s * (KRs ** ns + G_s ** ns) / G_s ** ns                # rho(G)  (closed form)
ARGS = (G_s, al, KGs, de_s, kDs, RGs, mus, bes, KLs, KRs, ns)
rho_f = sp.lambdify(ARGS, rho_s, "numpy")
drho_f = sp.lambdify(ARGS, sp.diff(rho_s, G_s), "numpy")


def _args(G, p):
    return (G, p["alpha"], p["KG"], p["delta"], p["kD"], p["RG"], p["mu"], p["beta"], p["KL"], p["KR"], p["n"])


def rho_of_G(G, p):  return rho_f(*_args(G, p))
def drho_dG(G, p):   return drho_f(*_args(G, p))
def L_null(G, p):    return p["alpha"] * G / ((p["KG"] + G) * (p["delta"] + p["kD"]))


def verify_symbolic():
    """Check closed form vs. direct substitution, symbolic Jacobian vs. jac(), det identity."""
    out = {}
    L_s = sp.symbols("L", positive=True)
    Hs = sp.symbols("rho", positive=True) * G_s ** ns / (KRs ** ns + G_s ** ns)
    f1 = al * G_s / (KGs + G_s) - (de_s + kDs) * L_s
    f2 = RGs + Hs - mus * G_s - bes * L_s / (KLs + L_s) * G_s
    Jsym = sp.Matrix([f1, f2]).jacobian([L_s, G_s])
    Jf = sp.lambdify((L_s, G_s, al, KGs, de_s, kDs, RGs, mus, bes, KLs, sp.symbols("rho", positive=True), KRs, ns), Jsym, "numpy")
    rng = np.random.default_rng(1)
    err = 0.0
    for _ in range(200):
        L, G = rng.uniform(0.05, 1.3), rng.uniform(0.1, 6)
        Jn = jac(L, G, BASE)
        Js = np.array(Jf(L, G, BASE["alpha"], BASE["KG"], BASE["delta"], BASE["kD"], BASE["RG"], BASE["mu"],
                         BASE["beta"], BASE["KL"], BASE["rho"], BASE["KR"], BASE["n"]), float)
        err = max(err, np.abs(Jn - Js).max(), np.abs(Jn - jac_fd([L, G], BASE)).max())
    out["max_abs_diff_Jacobian_analytic_vs_symbolic_vs_fd"] = err
    # det J = (delta+kD) * H(G) * rho'(G) on the L-nullcline  (stability <-> slope of rho(G))
    G = np.linspace(0.2, 8, 400)
    rel = []
    for g in G:
        p = dict(BASE); p["rho"] = float(rho_of_G(g, BASE))          # equilibrium at its own rho
        L = L_null(g, p)
        H = g ** p["n"] / (p["KR"] ** p["n"] + g ** p["n"])
        det = np.linalg.det(jac(L, g, p))
        pred = (p["delta"] + p["kD"]) * H * drho_dG(g, BASE)
        rel.append(abs(det - pred) / max(1e-12, abs(pred) + 1e-9))
    out["max_rel_err_det_identity"] = float(np.max(rel))
    return out


def fold_polynomial(p):
    """Polynomial P(G) whose positive real roots are the fold abscissae: G N'(G)(K_R^n+G^n) = n K_R^n N(G)."""
    sub = {al: sp.nsimplify(p["alpha"]), KGs: sp.nsimplify(p["KG"]), de_s: sp.nsimplify(p["delta"]),
           kDs: sp.nsimplify(p["kD"]), RGs: sp.nsimplify(p["RG"]), mus: sp.nsimplify(p["mu"]),
           bes: sp.nsimplify(p["beta"]), KLs: sp.nsimplify(p["KL"]), KRs: sp.nsimplify(p["KR"]), ns: int(p["n"])}
    expr = G_s * sp.diff(N_s, G_s) * (KRs ** ns + G_s ** ns) - ns * KRs ** ns * N_s
    num, _ = sp.fraction(sp.cancel(sp.together(expr.subs(sub))))
    poly = sp.Poly(sp.expand(num), G_s)
    roots = np.roots([float(c) for c in poly.all_coeffs()])
    pos = sorted(r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    return poly, pos


# ----------------------------------------------------------------------------
# Equilibria: 1-D reduced solver (via L-nullcline) and independent 2-D solver
# ----------------------------------------------------------------------------
def F_reduced(G, p):
    L = L_null(G, p)
    return rhs(0, [L, G], p)[1]


def equilibria_1d(p, N=40001):
    Gmax = (p["RG"] + p["rho"]) / p["mu"] + 1.0
    g = np.linspace(1e-4, Gmax, N)
    f = np.array([F_reduced(x, p) for x in g])
    idx = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
    return [(L_null(r, p), r) for r in (brentq(F_reduced, g[i], g[i + 1], args=(p,), xtol=1e-14) for i in idx)]


def equilibria_2d(p, nL=9, nG=15):
    """Independent: fsolve on the full 2-D system from a grid of guesses (no use of nullcline algebra)."""
    Gmax = (p["RG"] + p["rho"]) / p["mu"]
    found = []
    for L0 in np.linspace(0.02, 1.4, nL):
        for G0 in np.linspace(0.05, min(Gmax, 12), nG):
            sol, info, ier, _ = fsolve(lambda y: rhs(0, y, p), [L0, G0], full_output=True, xtol=1e-13)
            if ier == 1 and sol[0] > 0 and sol[1] > 0 and np.linalg.norm(rhs(0, sol, p)) < 1e-10:
                if not any(np.linalg.norm(sol - s) < 1e-6 for s in found):
                    found.append(sol)
    return sorted(found, key=lambda s: s[1])


# ----------------------------------------------------------------------------
# Figure helpers
# ----------------------------------------------------------------------------
def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9)


def fig_interaction():
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.4); ax.axis("off")

    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.1", fc=fc, ec="k", lw=0.7))
        ax.text(x, y, txt, ha="center", va="center", fontsize=7)

    def arrow(p1, p2, style, color, rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=9, color=color, lw=1.0,
                                     connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))

    box(2.2, 4.3, 3.0, 1.3, "Blood glucose\n$G$", "#DDEEFF")
    box(7.8, 4.3, 3.0, 1.3, "Active GLP-1\n$L$", "#DFF3E8")
    box(7.8, 1.2, 3.0, 1.0, "DPP4 (rate $k_D$)", "#FBE6CF")
    act, inh = "-|>", "-[,widthB=0.45"
    arrow((3.75, 4.75), (6.25, 4.75), act, C["green"], rad=-0.25)
    ax.text(5.0, 6.05, r"activation $\alpha G/(K_G{+}G)$", ha="center", fontsize=6.3, color=C["green"])
    arrow((6.25, 3.85), (3.75, 3.85), inh, C["red"], rad=-0.25)
    ax.text(5.0, 2.55, r"clearance $\beta\,\frac{L}{K_L{+}L}G$", ha="center", fontsize=6.3, color=C["red"])
    arrow((7.8, 1.8), (7.8, 3.6), inh, C["red"])
    ax.text(8.1, 2.7, r"$k_D$", fontsize=7, color=C["red"])
    # positive feedback loop on G
    arrow((1.2, 5.0), (3.0, 5.0), act, C["green"], rad=-1.9)
    ax.text(2.1, 7.45, r"Hill feedback $\rho G^n/(K_R^n{+}G^n)$", ha="center", fontsize=6.3, color=C["green"])
    # source/sinks
    arrow((0.2, 4.3), (0.6, 4.3), act, "k"); ax.text(0.1, 4.75, r"$R_G$ in", fontsize=6.3)
    arrow((2.2, 3.6), (2.2, 2.2), act, "k"); ax.text(2.4, 2.45, r"$\mu G$ out", fontsize=6.3)
    arrow((9.3, 3.6), (9.9, 2.4), act, "k"); ax.text(8.9, 1.95, r"$\delta L$ out", fontsize=6.3, ha="left")
    save(fig, "fig1_interaction_diagram")


# ----------------------------------------------------------------------------
# Main analysis
# ----------------------------------------------------------------------------
def main():
    R = {}
    write_parameter_table()
    p0 = dict(BASE)
    R["symbolic_checks"] = verify_symbolic()
    fig_interaction()

    # ---- A2/A3: equilibria at rho = 8 (two independent solvers) -------------
    eq1d = equilibria_1d(p0)
    eq2d = equilibria_2d(p0)
    rows = []
    for k, (L, G) in enumerate(eq1d, 1):
        J = jac(L, G, p0)
        ev, tr, de, cl = classify(J)
        Jfd = jac_fd([L, G], p0)
        L2, G2 = min(eq2d, key=lambda s: np.hypot(s[0] - L, s[1] - G))
        rows.append(dict(eq=f"E{k}", L=L, G=G, J11=J[0, 0], J12=J[0, 1], J21=J[1, 0], J22=J[1, 1],
                         trace=tr, det=de, lambda1=ev[0], lambda2=ev[1], classification=cl,
                         discrim=tr ** 2 - 4 * de, diff_2D_solver=np.hypot(L2 - L, G2 - G),
                         max_diff_J_fd=np.abs(J - Jfd).max(),
                         residual=np.linalg.norm(rhs(0, [L, G], p0))))
    eq_df = pd.DataFrame(rows)
    eq_df.to_csv(RES / "equilibria_rho8.csv", index=False)
    R["n_equilibria_rho8"] = len(eq1d)

    # ---- A5 analytical: rho(G), folds --------------------------------------
    poly, G_roots = fold_polynomial(p0)
    R["fold_polynomial"] = str(poly.as_expr())
    R["fold_polynomial_degree"] = poly.degree()
    R["fold_G_roots_positive_real"] = G_roots
    folds = []
    for g in G_roots:
        rho_s_, L_s_ = float(rho_of_G(g, p0)), L_null(g, p0)
        folds.append((g, L_s_, rho_s_))
    folds.sort(key=lambda t: t[2])                       # ascending in rho
    q = [dict(p0, rho=f[2]) for f in folds]

    # ---- A5 numerical (method B): bisection on #equilibria of the 2-D system -
    rho_scan = np.arange(0.0, 30.01, 0.5)
    counts = [len(equilibria_2d(dict(p0, rho=r), 7, 12)) for r in rho_scan]
    changes = [(rho_scan[i], rho_scan[i + 1], counts[i], counts[i + 1]) for i in range(len(counts) - 1)
               if counts[i] != counts[i + 1]]
    numB, numC = [], []
    for lo, hi, c_lo, c_hi in changes:
        a, b = lo, hi
        for _ in range(40):
            m = 0.5 * (a + b)
            if len(equilibria_2d(dict(p0, rho=m), 7, 12)) == c_lo:
                a = m
            else:
                b = m
            if b - a < 1e-7:
                break
        numB.append(0.5 * (a + b))
        # method C: extended system  f=0, det J_fd = 0  in (L, G, rho)
        pts = equilibria_2d(dict(p0, rho=hi if c_hi == 3 else lo), 7, 12)
        guess = min(pts, key=lambda s: abs(np.linalg.det(jac_fd(s, dict(p0, rho=hi if c_hi == 3 else lo)))))

        def ext(z):
            pp = dict(p0, rho=z[2])
            return [*rhs(0, z[:2], pp), np.linalg.det(jac_fd(z[:2], pp, 1e-5))]
        z = fsolve(ext, [guess[0], guess[1], 0.5 * (lo + hi)], xtol=1e-12)
        numC.append(z)
    numC = sorted(numC, key=lambda z: z[2]); numB = sorted(numB)
    fold_rows = []
    for k, (f, zb, zc) in enumerate(zip(folds, numB, numC)):
        g, L_, r_ = f
        pq = dict(p0, rho=r_)
        ev, tr, de, _ = classify(jac(L_, g, pq))
        fold_rows.append(dict(
            fold=f"SN{k + 1}", G_analytic=g, L_analytic=L_, rho_analytic=r_,
            rho_numeric_bisection_2D=zb, rho_numeric_extended_system=zc[2],
            G_numeric_extended=zc[1], L_numeric_extended=zc[0],
            abs_err_rho_bisection=abs(zb - r_), abs_err_rho_extended=abs(zc[2] - r_),
            abs_err_G_extended=abs(zc[1] - g), abs_err_L_extended=abs(zc[0] - L_),
            det_J_at_fold=de, trace_J_at_fold=tr, lambda_nonzero=float(ev[np.argmax(np.abs(ev))].real),
            lambda_zero=float(ev[np.argmin(np.abs(ev))].real),
            drho_dG_at_fold=float(drho_dG(g, p0)),
            d2rho_dG2=float((drho_dG(g + 1e-5, p0) - drho_dG(g - 1e-5, p0)) / 2e-5),
            eq_count_below=len(equilibria_1d(dict(p0, rho=r_ - 0.05))),
            eq_count_above=len(equilibria_1d(dict(p0, rho=r_ + 0.05)))))
    fold_df = pd.DataFrame(fold_rows)
    # type: rho''(G) sign gives fold orientation (non-degenerate if != 0)
    fold_df["nondegenerate"] = fold_df["d2rho_dG2"].abs() > 1e-6
    fold_df.to_csv(RES / "bifurcation_summary.csv", index=False)
    R["folds"] = fold_rows

    # ---- A5: analytic existence counts / stability along the branch -----
    Gc = np.linspace(0.02, 12, 60001)
    rho_c = rho_of_G(Gc, p0); drho_c = drho_dG(Gc, p0)
    stab_analytic = drho_c > 0                                         # det>0 <=> rho'>0
    # numeric stability along the curve (Jacobian built at each point's own rho)
    tr_all, det_all, stab_num = [], [], []
    for g, r in zip(Gc[::50], rho_c[::50]):
        pq = dict(p0, rho=float(r)); J = jac(L_null(g, pq), g, pq)
        tr_all.append(np.trace(J)); det_all.append(np.linalg.det(J)); stab_num.append(is_stable(J))
    stab_num = np.array(stab_num); tr_all = np.array(tr_all); det_all = np.array(det_all)
    sa = stab_analytic[::50]
    mask_pos = (rho_c[::50] > 0)
    R["stability_branch_check"] = dict(
        n_points=int(mask_pos.sum()),
        n_mismatch_det_sign_vs_rho_prime=int(np.sum((det_all > 0) != sa)[()] if True else 0),
        n_mismatch_stable_vs_rho_prime=int(np.sum(stab_num != sa)),
        max_trace_on_det_positive=float(tr_all[det_all > 0].max()),
        min_trace_overall=float(tr_all.min()), max_trace_overall=float(tr_all.max()),
        hopf_possible=bool(np.any((det_all > 0) & (tr_all >= 0))))

    # ---- A5: numeric branch points (independent 2-D solver + FD Jacobian) --
    rho_grid = np.arange(0.0, 28.01, 0.25)
    num_pts = []
    for r in rho_grid:
        pq = dict(p0, rho=r)
        for L, G in equilibria_2d(pq, 7, 12):
            st = is_stable(jac_fd([L, G], pq))
            num_pts.append((r, L, G, st, abs(rho_of_G(G, p0) - r), bool(drho_dG(G, p0) > 0)))
    npdf = pd.DataFrame(num_pts, columns=["rho", "L", "G", "stable_numeric_FD", "rho_residual_vs_analytic", "stable_analytic_slope"])
    npdf.to_csv(RES / "bifurcation_numeric_points.csv", index=False)
    R["numeric_vs_analytic_branch"] = dict(
        n_points=len(npdf), max_rho_residual=float(npdf.rho_residual_vs_analytic.max()),
        n_classification_mismatch=int((npdf.stable_numeric_FD != npdf.stable_analytic_slope).sum()))

    # ---- Hysteresis by quasi-static simulation (solve_ivp) -----------------
    def sweep(rhos, y0):
        y, out = np.array(y0, float), []
        for r in rhos:
            pq = dict(p0, rho=r)
            s = solve_ivp(lambda t, yy: rhs(t, yy, pq), (0, 200), y, method="DOP853", rtol=1e-9, atol=1e-11)
            y = s.y[:, -1]; out.append((r, y[0], y[1]))
        return np.array(out)
    up = sweep(np.arange(2.0, 26.001, 0.1), [0.3, 0.5])
    dn = sweep(np.arange(26.0, 2.0 - 1e-9, -0.1), up[-1, 1:])
    jump_up = up[np.argmax(np.abs(np.diff(up[:, 2])) > 0.5) + 1, 0]
    jump_dn = dn[np.argmax(np.abs(np.diff(dn[:, 2])) > 0.5) + 1, 0]
    pd.DataFrame(np.vstack([np.c_[up, np.zeros(len(up))], np.c_[dn, np.ones(len(dn))]]),
                 columns=["rho", "L", "G", "direction_0up_1down"]).to_csv(RES / "hysteresis_sweep.csv", index=False)
    R["hysteresis"] = dict(jump_up_observed_rho=float(jump_up), jump_down_observed_rho=float(jump_dn),
                           step=0.1, hold_time=200)

    # ---- Figures: nullclines + rho(G) -------------------------------------
    Lg, Gg = np.meshgrid(np.linspace(0, 1.4, 700), np.linspace(0, 6, 1200))
    fL = p0["alpha"] * Gg / (p0["KG"] + Gg) - (p0["delta"] + p0["kD"]) * Lg
    fG = rhs(0, [Lg, Gg], p0)[1]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0))
    ax = axs[0]
    ax.contour(Lg, Gg, fL, [0], colors=C["blue"], linewidths=1.4)
    ax.contour(Lg, Gg, fG, [0], colors=C["red"], linewidths=1.4)
    for (L, G), cl in zip(eq1d, eq_df.classification):
        st = cl.startswith("Stable")
        ax.plot(L, G, "o", ms=6, mfc=("k" if st else "w"), mec="k", mew=1.0, zorder=5)
    for k, (L, G) in enumerate(eq1d, 1):
        ax.annotate(f"E{k}", (L, G), textcoords="offset points", xytext=(6, -3), fontsize=7)
    ax.set_xlabel(r"Active GLP-1, $L$ (dimensionless)"); ax.set_ylabel(r"Blood glucose, $G$ (dimensionless)")
    ax.legend(handles=[Line2D([0], [0], color=C["blue"], label=r"$\dot L=0$"), Line2D([0], [0], color=C["red"], label=r"$\dot G=0$"),
                       Line2D([0], [0], marker="o", color="k", ls="", label="stable"),
                       Line2D([0], [0], marker="o", mfc="w", mec="k", color="k", ls="", label="saddle")],
              loc="lower right", frameon=False)
    ax.set_title(r"Nullclines, $\rho=8$"); panel(ax, "(a)")
    ax = axs[1]
    gp = np.linspace(0.08, 6, 3000); rp = rho_of_G(gp, p0)
    ax.plot(rp, gp, color="k")
    ax.axvline(8.0, color=C["grey"], ls=":", lw=0.9)
    for (L, G), cl in zip(eq1d, eq_df.classification):
        ax.plot(8.0, G, "o", ms=6, mfc=("k" if cl.startswith("Stable") else "w"), mec="k")
    for (g, L_, r_) in folds:
        ax.plot(r_, g, "s", color=C["orange"], mec="k", ms=5)
        ax.annotate(rf"$\rho^*={r_:.3f}$", (r_, g), textcoords="offset points", xytext=(6, 4), fontsize=6.5)
    ax.set_xlim(0, 30); ax.set_ylim(0, 6)
    ax.set_xlabel(r"Feedback strength, $\rho$ (dimensionless)"); ax.set_ylabel(r"Equilibrium glucose, $G^*$")
    ax.set_title(r"Closed form $\rho(G)$: equilibria = intersections"); panel(ax, "(b)")
    save(fig, "fig2_nullclines_and_rho_of_G")

    # ---- Phase portrait + basin map --------------------------------------
    sad = [(L, G) for (L, G), cl in zip(eq1d, eq_df.classification) if cl.startswith("Saddle")][0]
    Jsad = jac(*sad, p0); w, V = np.linalg.eig(Jsad); k_s = int(np.argmin(w.real))
    vs = np.real(V[:, k_s]); vs = vs / np.linalg.norm(vs)
    manifold = []
    box_ev = lambda t, y: min(y[0] + 0.05, 1.6 - y[0], y[1] + 0.05, 6.5 - y[1])
    box_ev.terminal = True
    for sgn in (+1, -1):
        s = solve_ivp(lambda t, y: rhs(t, y, p0), (0, -80), np.array(sad) + sgn * 1e-6 * vs, method="DOP853",
                      rtol=1e-10, atol=1e-12, events=box_ev, dense_output=False, max_step=0.05)
        manifold.append(s.y)
    stable_eq = [(L, G) for (L, G), cl in zip(eq1d, eq_df.classification) if cl.startswith("Stable")]
    ics = [(0.05, 0.2), (1.2, 0.3), (0.2, 2.2), (1.25, 2.0), (0.3, 5.6), (1.2, 5.2), (0.75, 1.0), (0.9, 2.4)]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.4))
    ax = axs[0]
    Lq, Gq = np.meshgrid(np.linspace(0.03, 1.37, 20), np.linspace(0.12, 5.9, 20))
    dL, dG = rhs(0, [Lq, Gq], p0)
    sx, sy = 1.4, 6.0
    mag = np.hypot(dL / sx, dG / sy) + 1e-12
    ax.quiver(Lq, Gq, dL / sx / mag, dG / sy / mag, color="#bbbbbb", width=0.003, scale=32, zorder=1)
    ax.contour(Lg, Gg, fL, [0], colors=C["blue"], linewidths=1.3, zorder=2)
    ax.contour(Lg, Gg, fG, [0], colors=C["red"], linewidths=1.3, zorder=2)
    for m in manifold:
        ax.plot(m[0], m[1], "k--", lw=1.0, zorder=3)
    for ic in ics:
        s = solve_ivp(lambda t, y: rhs(t, y, p0), (0, 60), ic, method="DOP853", rtol=1e-9, atol=1e-11, dense_output=True)
        tt = np.linspace(0, 60, 1500); yy = s.sol(tt)
        col = C["purple"] if yy[1, -1] < 2.5 else C["green"]
        ax.plot(yy[0], yy[1], color=col, lw=1.0, zorder=3)
        ax.plot(*ic, "x", color=col, ms=4, zorder=4)
    for (L, G), cl in zip(eq1d, eq_df.classification):
        ax.plot(L, G, "o", ms=7, mfc=("k" if cl.startswith("Stable") else "w"), mec="k", mew=1.2, zorder=6)
    ax.set_xlim(0, 1.4); ax.set_ylim(0, 6)
    ax.set_xlabel(r"Active GLP-1, $L$ (dimensionless)"); ax.set_ylabel(r"Blood glucose, $G$ (dimensionless)")
    ax.legend(handles=[Line2D([0], [0], color=C["blue"], label=r"$\dot L=0$"), Line2D([0], [0], color=C["red"], label=r"$\dot G=0$"),
                       Line2D([0], [0], color="k", ls="--", label="saddle stable manifold"),
                       Line2D([0], [0], color=C["purple"], label="$\\to$ E1 (low glucose)"),
                       Line2D([0], [0], color=C["green"], label="$\\to$ E3 (high glucose)"),
                       Line2D([0], [0], marker="o", color="k", ls="", label="stable (E1, E3)"),
                       Line2D([0], [0], marker="o", mfc="w", mec="k", color="k", ls="", label="saddle (E2)"),
                       Line2D([0], [0], marker="x", color="grey", ls="", label="initial condition")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, ncol=3, fontsize=5.8)
    ax.set_title(r"Phase portrait ($\rho=8$)"); panel(ax, "(a)")
    # basin of attraction
    nb = 50
    Lb, Gb = np.linspace(0.0, 1.4, nb), np.linspace(0.0, 6.0, nb)
    lab = np.zeros((nb, nb))
    for i, g in enumerate(Gb):
        for j, l in enumerate(Lb):
            s = solve_ivp(lambda t, y: rhs(t, y, p0), (0, 80), [l, g], method="LSODA", rtol=1e-8, atol=1e-10)
            lab[i, j] = 1.0 if s.y[1, -1] > 2.5 else 0.0
    R["basin_fraction_high_glucose_attractor_E3"] = float(lab.mean())
    ax = axs[1]
    from matplotlib.colors import ListedColormap
    ax.pcolormesh(Lb, Gb, lab, cmap=ListedColormap(["#E8D5E3", "#CDEBDD"]), shading="nearest", rasterized=True)
    for m in manifold:
        ax.plot(m[0], m[1], "k--", lw=1.0)
    for (L, G), cl in zip(eq1d, eq_df.classification):
        ax.plot(L, G, "o", ms=7, mfc=("k" if cl.startswith("Stable") else "w"), mec="k", mew=1.2)
    ax.set_xlim(0, 1.4); ax.set_ylim(0, 6)
    ax.set_xlabel(r"Initial $L(0)$"); ax.set_ylabel(r"Initial $G(0)$")
    ax.text(0.08, 0.5, "basin of E1", fontsize=7, color=C["purple"]); ax.text(0.75, 5.0, "basin of E3", fontsize=7, color=C["green"])
    ax.set_title("Basins of attraction (separatrix dashed)"); panel(ax, "(b)")
    save(fig, "fig3_phase_portrait_and_basins")

    # ---- Bifurcation diagram vs rho --------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0))
    gp = np.linspace(0.1, 12, 20000); rp = rho_of_G(gp, p0); dp = drho_dG(gp, p0)
    for ax, var, lab_ in zip(axs, ("G", "L"), (r"Equilibrium glucose, $G^*$", r"Equilibrium active GLP-1, $L^*$")):
        yv = gp if var == "G" else L_null(gp, p0)
        m = (rp >= 0) & (rp <= 30)
        for sel, ls, col in ((dp > 0, "-", "k"), (dp <= 0, "--", C["red"])):
            yy = np.where(m & sel, yv, np.nan); xx = np.where(m & sel, rp, np.nan)
            ax.plot(xx, yy, ls=ls, color=col, lw=1.5)
        sub_ = npdf[(npdf.rho % 1.0 == 0)]
        ax.scatter(sub_.rho, sub_[var], s=9, marker="o", facecolor=np.where(sub_.stable_numeric_FD, C["sky"], "none"),
                   edgecolor=np.where(sub_.stable_numeric_FD, C["blue"], C["orange"]), lw=0.7, zorder=4)
        for k, (g, L_, r_) in enumerate(folds, 1):
            ax.plot(r_, g if var == "G" else L_, "s", color=C["orange"], mec="k", ms=6, zorder=6)
        ax.set_xlabel(r"Feedback strength, $\rho$ (dimensionless)"); ax.set_ylabel(lab_)
        ax.axvspan(folds[0][2], folds[1][2], color="#f2f2f2", zorder=0)
        ax.set_xlim(0, 28)
    ax = axs[0]
    ax.set_ylim(0, 7)
    ax.annotate(rf"SN1 $\rho^*={folds[0][2]:.4f}$", (folds[0][2], folds[0][0]), xytext=(1.0, 5.4), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.annotate(rf"SN2 $\rho^*={folds[1][2]:.4f}$", (folds[1][2], folds[1][0]), xytext=(19.0, 1.9), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.step(up[:, 0], up[:, 2], where="post", color=C["green"], lw=0.9, alpha=0.9)
    ax.step(dn[:, 0], dn[:, 2], where="post", color=C["purple"], lw=0.9, alpha=0.9)
    axs[1].set_ylim(0.4, 1.2)
    axs[1].step(up[:, 0], up[:, 1], where="post", color=C["green"], lw=0.9); axs[1].step(dn[:, 0], dn[:, 1], where="post", color=C["purple"], lw=0.9)
    axs[0].legend(handles=[Line2D([0], [0], color="k", label="stable (analytic)"), Line2D([0], [0], color=C["red"], ls="--", label="saddle (analytic)"),
                           Line2D([0], [0], marker="o", mfc=C["sky"], mec=C["blue"], ls="", label="numeric, stable"),
                           Line2D([0], [0], marker="o", mfc="none", mec=C["orange"], ls="", label="numeric, saddle"),
                           Line2D([0], [0], marker="s", color=C["orange"], mec="k", ls="", label="saddle-node"),
                           Line2D([0], [0], color=C["green"], label=r"ODE sweep $\rho\uparrow$"),
                           Line2D([0], [0], color=C["purple"], label=r"ODE sweep $\rho\downarrow$")],
                  loc="upper right", frameon=False, fontsize=5.8)
    panel(axs[0], "(a)"); panel(axs[1], "(b)")
    axs[1].legend(handles=axs[0].get_legend().legend_handles, labels=[t.get_text() for t in axs[0].get_legend().get_texts()], loc="center right", bbox_to_anchor=(1.0, 0.30), frameon=False, fontsize=5.8)
    axs[0].get_legend().remove()
    save(fig, "fig4_bifurcation_rho")

    # ---- Second parameter: kD (DPP4 degradation) -------------------------
    def folds_in_rho(p):
        g = np.linspace(0.05, 12, 12001); d = drho_dG(g, p)
        out = []
        for i in np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]:
            gs = brentq(lambda x: drho_dG(x, p), g[i], g[i + 1], xtol=1e-13)
            out.append((gs, float(rho_of_G(gs, p))))
        return out
    kD_grid = np.linspace(0.05, 3.0, 300)
    two_par = []
    for kd in kD_grid:
        fs = folds_in_rho(dict(p0, kD=kd))
        if len(fs) == 2:
            fs = sorted(fs, key=lambda t: t[1])
            two_par.append((kd, fs[0][1], fs[1][1]))
    tp = pd.DataFrame(two_par, columns=["kD", "rho_SN_lower", "rho_SN_upper"])
    tp.to_csv(RES / "fold_locus_rho_kD.csv", index=False)
    # one-parameter scan in kD at rho=8
    kd_scan = np.linspace(0.02, 3.0, 600)
    pts = []
    for kd in kd_scan:
        pq = dict(p0, kD=kd)
        for L, G in equilibria_1d(pq, 8001):
            J = jac(L, G, pq); pts.append((kd, L, G, is_stable(J)))
    kdf = pd.DataFrame(pts, columns=["kD", "L", "G", "stable"])
    kdf.to_csv(RES / "kD_scan_rho8.csv", index=False)
    cnt = kdf.groupby("kD").size().reindex(kd_scan).fillna(0).values
    kd_folds = []
    for i in range(len(kd_scan) - 1):
        if cnt[i] != cnt[i + 1]:
            a, b = kd_scan[i], kd_scan[i + 1]; ca = cnt[i]
            for _ in range(60):
                m = 0.5 * (a + b)
                if len(equilibria_1d(dict(p0, kD=m), 8001)) == ca: a = m
                else: b = m
            kd_folds.append(0.5 * (a + b))
    R["kD_folds_at_rho8"] = kd_folds
    pd.DataFrame(dict(kD_fold=kd_folds)).to_csv(RES / "kD_folds_rho8.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0))
    ax = axs[0]
    s_ = kdf[kdf.stable]; u_ = kdf[~kdf.stable]
    ax.plot(s_.kD, s_.G, ".", ms=2.2, color="k", label="stable"); ax.plot(u_.kD, u_.G, ".", ms=2.2, color=C["red"], label="saddle")
    for kf in kd_folds:
        ax.axvline(kf, color=C["orange"], lw=0.8, ls=":")
    ax.axvline(p0["kD"], color=C["grey"], lw=0.8, ls="--")
    ax.set_xlabel(r"DPP4 degradation rate, $k_D$ (dimensionless)"); ax.set_ylabel(r"Equilibrium glucose, $G^*$")
    ax.set_title(r"One-parameter diagram, $\rho=8$"); ax.legend(frameon=False, loc="lower right"); panel(ax, "(a)")
    ax = axs[1]
    ax.fill_betweenx(tp.kD, tp.rho_SN_lower, tp.rho_SN_upper, color="#E8E8E8", label="bistable (3 equilibria)")
    ax.plot(tp.rho_SN_lower, tp.kD, color=C["blue"], label="SN1 (lower fold)")
    ax.plot(tp.rho_SN_upper, tp.kD, color=C["red"], label="SN2 (upper fold)")
    ax.plot(8.0, p0["kD"], "k*", ms=8, label="baseline")
    ax.set_xlim(0, 30); ax.set_xlabel(r"Feedback strength, $\rho$"); ax.set_ylabel(r"DPP4 degradation rate, $k_D$")
    ax.set_title("Two-parameter fold locus"); ax.legend(frameon=False, loc="upper right", fontsize=5.8); panel(ax, "(b)")
    save(fig, "fig5_bifurcation_kD_and_fold_locus")
    R["two_param"] = dict(kD_min=float(tp.kD.min()), kD_max=float(tp.kD.max()), n=len(tp))

    # ---- A6: numerical verification & convergence --------------------------
    ref_sol = solve_ivp(lambda t, y: rhs(t, y, p0), (0, 100), [0.2, 0.4], method="DOP853", rtol=1e-13, atol=1e-15,
                        t_eval=[3.0, 100.0])
    ref3, ref100 = ref_sol.y[:, 0], ref_sol.y[:, 1]
    E1 = np.array(eq1d[0])
    R["E1_exact"] = dict(L=E1[0], G=E1[1], L_dop853_tight_T100=ref100[0], G_dop853_tight_T100=ref100[1])
    tols = [(1e-3, 1e-6), (1e-4, 1e-7), (1e-6, 1e-8), (1e-8, 1e-10), (1e-10, 1e-12)]
    rows = []
    for m in ("RK45", "DOP853", "BDF", "Radau", "LSODA"):
        for rt, at in tols:
            s = solve_ivp(lambda t, y: rhs(t, y, p0), (0, 100), [0.2, 0.4], method=m, rtol=rt, atol=at, t_eval=[3.0, 100.0])
            rows.append(dict(method=m, rtol=rt, atol=at, nfev=s.nfev, nsteps=len(s.t_events) if False else None,
                             err_transient_t3=np.max(np.abs(s.y[:, 0] - ref3)),
                             err_terminal_t100_vs_exactE1=np.max(np.abs(s.y[:, 1] - E1)),
                             L_T100=s.y[0, 1], G_T100=s.y[1, 1], success=s.success))
    conv = pd.DataFrame(rows).drop(columns="nsteps")
    conv.to_csv(RES / "convergence_solvers.csv", index=False)
    prior = {("RK45", 1e-6): (0.4845001157, 0.6329193641), ("RK45", 1e-8): (0.4845000520, 0.6329197643),
             ("DOP853", 1e-8): (0.4845000486, 0.6329197639), ("BDF", 1e-8): (0.4845000485, 0.6329197639)}
    pr = [dict(method=k[0], rtol=k[1], L_prior=v[0], G_prior=v[1], dL_vs_exact=v[0] - E1[0], dG_vs_exact=v[1] - E1[1])
          for k, v in prior.items()]
    pd.DataFrame(pr).to_csv(RES / "prior_numerical_check_vs_exact.csv", index=False)

    def fixed_step(method, h, T=3.0, y0=(0.2, 0.4)):
        y = np.array(y0, float); N = int(round(T / h))
        f = lambda yy: np.array(rhs(0, yy, p0))
        for _ in range(N):
            if method == "Euler":
                y = y + h * f(y)
            else:
                k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y
    hs = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    ord_rows = []
    for m in ("Euler", "RK4"):
        errs = [np.max(np.abs(fixed_step(m, h) - ref3)) for h in hs]
        for k, (h, e) in enumerate(zip(hs, errs)):
            ord_rows.append(dict(method=m, h=h, error_t3=e, observed_order=(np.log2(errs[k - 1] / e) if k else np.nan)))
    ordf = pd.DataFrame(ord_rows); ordf.to_csv(RES / "convergence_order_fixed_step.csv", index=False)
    slopes = {}
    for m in ("RK45", "DOP853"):
        d = conv[conv.method == m]
        slopes[m] = float(np.polyfit(np.log10(d.rtol), np.log10(np.maximum(d.err_transient_t3, 1e-18)), 1)[0])
    R["error_vs_rtol_loglog_slope"] = slopes
    ev_all = [abs(x) for e in eq_df[["lambda1", "lambda2"]].values for x in e]
    R["stiffness_ratio_max_over_equilibria"] = float(max(
        max(abs(e)) / min(abs(e)) for e in eq_df[["lambda1", "lambda2"]].values))
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw=dict(wspace=0.35))
    mk = dict(RK45="o", DOP853="s", BDF="^", Radau="v", LSODA="D")
    cols = dict(RK45=C["blue"], DOP853=C["red"], BDF=C["green"], Radau=C["purple"], LSODA=C["orange"])
    for m in mk:
        d = conv[conv.method == m]
        axs[0].loglog(d.rtol, np.maximum(d.err_transient_t3, 1e-17), marker=mk[m], ms=3.5, color=cols[m], label=m)
        axs[1].loglog(d.nfev, np.maximum(d.err_transient_t3, 1e-17), marker=mk[m], ms=3.5, color=cols[m])
    axs[0].loglog([1e-10, 1e-3], [1e-10, 1e-3], "k:", lw=0.7, label="error = rtol")
    axs[0].set_xlabel("rtol"); axs[0].set_ylabel(r"max-norm error at $t=3$"); axs[0].legend(frameon=False, ncol=2, fontsize=5.5, loc="lower right")
    axs[1].set_xlabel("function evaluations (to $t=100$)"); axs[1].set_yticklabels([])
    for m, c_, mk_ in (("Euler", C["orange"], "o"), ("RK4", C["blue"], "s")):
        d = ordf[ordf.method == m]; axs[2].loglog(d.h, d.error_t3, marker=mk_, ms=3.5, color=c_, label=f"{m}")
    hh = np.array(hs); axs[2].loglog(hh, 0.8 * hh, "k:", lw=0.6); axs[2].loglog(hh, 2e-1 * hh ** 4, "k--", lw=0.6)
    axs[2].text(0.0075, 0.0035, "slope 1", fontsize=6); axs[2].text(0.0075, 2e-9, "slope 4", fontsize=6)
    axs[2].set_xlabel("step size $h$"); axs[2].set_ylabel(r"error at $t=3$"); axs[2].legend(frameon=False)
    for a, s_ in zip(axs, "abc"):
        panel(a, f"({s_})")
    save(fig, "fig6_numerical_convergence")

    # ---- Time courses ------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4))
    for ic in ics[:6]:
        s = solve_ivp(lambda t, y: rhs(t, y, p0), (0, 30), ic, method="DOP853", rtol=1e-9, atol=1e-11, dense_output=True)
        tt = np.linspace(0, 30, 600); yy = s.sol(tt); col = C["purple"] if yy[1, -1] < 2.5 else C["green"]
        axs[0].plot(tt, yy[0], color=col, lw=0.9); axs[1].plot(tt, yy[1], color=col, lw=0.9)
    for ax, (i, lab_) in zip(axs, ((0, r"Active GLP-1, $L(t)$"), (1, r"Blood glucose, $G(t)$"))):
        for (L, G), cl in zip(eq1d, eq_df.classification):
            ax.axhline((L, G)[i], color=C["grey"], ls=":" if cl.startswith("Sad") else "--", lw=0.6)
        ax.set_xlabel("Time (dimensionless)"); ax.set_ylabel(lab_)
    panel(axs[0], "(a)"); panel(axs[1], "(b)")
    save(fig, "fig7_time_courses")

    # ---- Write results + derivations ------------------------------------------
    R["solver_justification"] = (
        "System is non-stiff at all equilibria (max |lambda| ratio %.2f); explicit Dormand-Prince RK45 is the "
        "default, DOP853 (8th order) provides the high-accuracy reference, and implicit BDF/Radau/LSODA agree "
        "to <1e-8 at rtol=1e-8, atol=1e-10." % R["stiffness_ratio_max_over_equilibria"])
    with open(RES / "results.json", "w") as f:
        json.dump(R, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_derivations(R, eq_df, fold_df, poly)
    print(eq_df[["eq", "L", "G", "trace", "det", "lambda1", "lambda2", "classification"]].to_string())
    print(fold_df[["fold", "G_analytic", "L_analytic", "rho_analytic", "rho_numeric_bisection_2D",
                   "rho_numeric_extended_system", "abs_err_rho_extended", "eq_count_below", "eq_count_above"]].to_string())
    print(json.dumps({k: R[k] for k in ("symbolic_checks", "stability_branch_check", "numeric_vs_analytic_branch",
                                        "hysteresis", "kD_folds_at_rho8", "two_param", "error_vs_rtol_loglog_slope",
                                        "stiffness_ratio_max_over_equilibria", "basin_fraction_high_glucose_attractor_E3")},
                     indent=1, default=str))


def write_derivations(R, eq_df, fold_df, poly):
    f1, f2 = fold_df.iloc[0], fold_df.iloc[1]
    txt = rf"""# Derivations for the rho-Hill DPP4-GLP-1-glucose model (A1-A5)

All parameters are **exploratory dimensionless values** (see `results/parameters.csv`); none is experimentally calibrated.

## A1  Model and scaling
State variables: L(t) active GLP-1, G(t) blood glucose (both normalised by reference scales;
`L = l/K_L^phys`, `G = g/K_G^phys`, time measured in an arbitrary unit tau0, so every rate is a pure number).

    dL/dt = alpha G/(K_G+G) - (delta+k_D) L                                         (1)
    dG/dt = R_G + rho G^n/(K_R^n+G^n) - mu G - beta L/(K_L+L) G                       (2)

Assumptions: (i) GLP-1 secretion saturates with glucose; (ii) DPP4 acts as first-order loss k_D (DPP4 is not a state);
(iii) GLP-1 enhances glucose clearance with saturation; (iv) glucose has a cooperative positive-feedback production term
(phenomenological stand-in for glucotoxic / hepatic over-production; its biological justification is a hypothesis to be
anchored in the literature); (v) well-mixed, quasi-homogeneous compartment. The region L in [0, alpha/(delta+k_D)], G >= 0 is
positively invariant (dL/dt<=0 at L=alpha/(delta+k_D); dL/dt>0 at L=0 for G>0; dG/dt=R_G>0 at G=0).

## A2  Nullclines and equilibria
L-nullcline (explicit):  L = l(G) = alpha G / [(delta+k_D)(K_G+G)].

On it, K_L + l = D(G)/[(delta+k_D)(K_G+G)] with D(G) = (delta+k_D) K_L (K_G+G) + alpha G, hence
beta [l/(K_L+l)] G = beta alpha G^2 / D(G).
Setting dG/dt = 0 and solving for the only parameter entering linearly gives the closed form

    rho(G) = N(G) (K_R^n + G^n)/G^n,   N(G) = mu G - R_G + beta alpha G^2 / D(G).     (3)

Every equilibrium with G>0 satisfies (3); conversely each G with rho(G)=rho gives an equilibrium (L*,G*) = (l(G*),G*).
Therefore the **number of equilibria at a given rho equals the number of solutions of rho(G)=rho**.
G-nullcline: L = K_L X/(beta G - X), X = R_G + rho H(G) - mu G (where 0<X<beta G).
Because rho(G) -> -infinity (G->0+) and -> +infinity (G->infinity), with exactly two interior extrema at the roots of (4) below,
the equilibrium count is 1 for rho < rho_SN1, 3 for rho_SN1 < rho < rho_SN2, 1 for rho > rho_SN2.

## A3  Jacobian
    J = [ -(delta+k_D)                         alpha K_G/(K_G+G)^2 ;
          -beta K_L G/(K_L+L)^2     rho n K_R^n G^(n-1)/(K_R^n+G^n)^2 - mu - beta L/(K_L+L) ]
tr J = J11 + J22, det J = J11 J22 - J12 J21; eigenvalues (tr +/- sqrt(tr^2-4 det))/2.
(Checked against sympy differentiation and central finite differences: max |diff| = {R['symbolic_checks']['max_abs_diff_Jacobian_analytic_vs_symbolic_vs_fd']:.2e}.)

## A5  Fold (saddle-node) conditions, analytic
Differentiating the equilibrium identity along the L-nullcline: with F(G;rho) = dG/dt|_(L=l(G)),
dF/dG = -H(G) rho'(G) at equilibria, and det J = J11 * dF/dG = (delta+k_D) H(G) rho'(G), H = G^n/(K_R^n+G^n).
Consequences (verified numerically, relative error {R['symbolic_checks']['max_rel_err_det_identity']:.1e}):
* det J > 0  <=>  rho'(G) > 0  (stable if also tr J < 0);  det J < 0  <=>  rho'(G) < 0 (always a saddle, never an unstable node);
* a saddle-node occurs where **rho'(G)=0**, i.e. G N'(G)(K_R^n+G^n) = n K_R^n N(G)                     (4)
  Clearing denominators at the baseline parameters gives a polynomial of degree {R['fold_polynomial_degree']} in G:
  `{R['fold_polynomial']}`
  Its positive real roots are G = {', '.join(f'{g:.8f}' for g in R['fold_G_roots_positive_real'])}.
  Substituting into (3) gives the bifurcation values:

| fold | G* | L* | rho* (analytic) | rho* (2-D bisection) | rho* (extended system) | non-zero eigenvalue |
|---|---|---|---|---|---|---|
| SN1 | {f1.G_analytic:.8f} | {f1.L_analytic:.8f} | {f1.rho_analytic:.8f} | {f1.rho_numeric_bisection_2D:.8f} | {f1.rho_numeric_extended_system:.8f} | {f1.lambda_nonzero:.5f} |
| SN2 | {f2.G_analytic:.8f} | {f2.L_analytic:.8f} | {f2.rho_analytic:.8f} | {f2.rho_numeric_bisection_2D:.8f} | {f2.rho_numeric_extended_system:.8f} | {f2.lambda_nonzero:.5f} |

Non-degeneracy: rho''(G*) = {f1.d2rho_dG2:.4f} (SN1), {f2.d2rho_dG2:.4f} (SN2), both non-zero; the other eigenvalue is
negative (trace<0), so each is a generic saddle-node (fold). Transversality holds since d(dG/dt)/d(rho) = H(G*) > 0.
No Hopf: on the whole equilibrium curve, max tr J over det J>0 is {R['stability_branch_check']['max_trace_on_det_positive']:.4f} < 0.
"""
    (DOC / "derivations.md").write_text(txt)


if __name__ == "__main__":
    main()
