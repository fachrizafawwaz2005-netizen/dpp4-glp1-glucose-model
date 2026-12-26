#!/usr/bin/env python3
"""Checks that numbers quoted in latex/paper.tex match results/*.csv|json, and that every label is referenced."""
import json, re, sys
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent; tex = (R / "latex/paper.tex").read_text(encoding="utf-8"); res = R / "results"
fo = pd.read_csv(res / "bifurcation_summary.csv"); eq = pd.read_csv(res / "equilibria_rho8.csv")
gp = pd.read_csv(res / "group_P_bistable.csv").set_index("scheme"); hc = pd.read_csv(res / "herman_consistency.csv")
gs = json.load(open(res / "group_space_summary.json")); rj = json.load(open(res / "results.json"))
qs = pd.read_csv(res / "qssa_comparison.csv"); cv = pd.read_csv(res / "convergence_solvers.csv"); ts = json.load(open(res / "topp_summary.json"))["fold"]
checks = []
def has(desc, s): checks.append((desc, s, s in tex))
for _, r in fo.iterrows():
    has(f"{r['fold']} rho*", f"{r['rho_analytic']:.8f}"); has(f"{r['fold']} G*", f"{r['G_analytic']:.8f}"); has(f"{r['fold']} L*", f"{r['L_analytic']:.8f}")
for _, r in eq.iterrows():
    has(f"{r['eq']} L*", f"{r['L']:.6f}"); has(f"{r['eq']} G*", f"{r['G']:.6f}")
for k in ("lin20", "lin50", "log2"): has(f"P(bistable) {k}", f"{gp.loc[k,'P_bistable']:.3f}")
f80 = hc[hc.inhibition == 0.8].sort_values("DPP4_share")
for v in f80.fold_L_low: has("Herman fold", f"{v:.2f}")
fate = gs["inhibition_fate_among_bistable_lin20"]; has("inhibition fate low", f"{100*fate['monostable_low']:.1f}"); has("n bistable lin20", str(gs["n_bistable_lin20_baseline"]))
has("kD fold 1", f"{rj['kD_folds_at_rho8'][0]:.4f}"); has("kD fold 2", f"{rj['kD_folds_at_rho8'][1]:.4f}")
has("basin fraction", f"{100*rj['basin_fraction_high_glucose_attractor_E3']:.1f}")
has("sum S1 group", f"{gs['sobol_sum_S1']:.2f}"); has("stiffness", f"{rj['stiffness_ratio_max_over_equilibria']:.1f}")
has("Topp d0*", f"{ts['d0_star_analytic']:.4f}")
q = qs.groupby("s").max_abs_err_G.max(); has("QSSA s=1", f"{q.loc[1.0]:.3f}"); has("QSSA s=0.05", f"{q.loc[0.05]:.3f}")
bad = [c for c in checks if not c[2]]
for d, s, ok in checks: print(("OK   " if ok else "MISS ") + f"{d}: {s}")
labels = set(re.findall(r"\\label\{([^}]+)\}", tex)); refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex))
unref = sorted(l for l in labels - refs if not l.startswith("eq:"))
print("labels never referenced (non-equation):", unref); print("referenced but undefined:", sorted(refs - labels))
print("placeholder tokens:", re.findall(r"PENDING|TODO|to-be-inserted|<to be", tex))
sys.exit(1 if bad else 0)
