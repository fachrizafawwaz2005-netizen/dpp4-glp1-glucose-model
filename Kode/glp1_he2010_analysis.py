#!/usr/bin/env python3
"""
Q5: verification and descriptive comparison of the digitised GLP-1 curves of He et al. (2010) (Fig. 2B).

   python kode/glp1_he2010_analysis.py [--data-dir data/he2010] [--out-root .]

Design rules (no exceptions):
  * parse files with OR without header, comma/semicolon/tab separated;  report what was assumed;
  * statistics on RAW digitised points only; interpolated values are never counted as observations;
  * 'observed-window AUC' (trapezoid over the digitised time span) is NEVER reported as the paper's AUE(0,24 h);
    an edge-extended estimate (constant extrapolation to 0 and 24 h) is given separately and labelled approximate;
  * the model is NOT fitted: an autonomous 2-state ODE cannot represent meals or vildagliptin PK/PD, and with a free
    secretion function S(t) a one-state GLP-1 model fits any curve (non-identifiable). The only identifiable
    quantity from GLP-1 alone is the product (DPP4 share x mean inhibition); it is reported, not tested for 'fit'.
  * GLP-1 data alone cannot validate the two-state GLP-1-glucose model.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

LEG = None
def read_xy(path):
    rows, notes = [], []
    for ln in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        ln = ln.strip()
        if not ln: continue
        parts = [p for p in re.split(r"[;,\t]", ln) if p.strip() != ""]
        try:
            vals = [float(p.replace(" ", "")) for p in parts[:2]]
            if len(vals) == 2: rows.append(vals)
        except ValueError:
            notes.append(f"skipped non-numeric line: {ln[:40]!r}")
    if not rows: raise ValueError(f"{path}: no numeric x,y rows")
    d = pd.DataFrame(rows, columns=["t_h", "glp1_pmolL"])
    notes.append("header present" if any("skipped" in n for n in notes) else "no header (parsed as headerless x,y)")
    raw_sorted = bool(d.t_h.is_monotonic_increasing)
    return d.sort_values("t_h").reset_index(drop=True), notes, raw_sorted

def descr(d, T0=0.0, T1=24.0):
    t, y = d.t_h.values, d.glp1_pmolL.values
    auc = float(np.trapezoid(y, t)); span = t[-1] - t[0]
    ext = auc + y[0] * (t[0] - T0) + y[-1] * (T1 - t[-1])          # constant edge extrapolation (approximation)
    return dict(n=len(d), t_min=t[0], t_max=t[-1], window_h=span, y_min=y.min(), y_max=y.max(), peak=y.max(),
                t_peak=t[y.argmax()], auc_observed_window=auc, mean_observed_window=auc / span,
                aue_0_24_edge_extended_approx=ext, mean_x24=auc / span * 24.0,
                n_duplicate_times=int(pd.Series(t).duplicated().sum()), n_negative=int((y < 0).sum()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="data/he2010"); ap.add_argument("--out-root", default=".")
    a = ap.parse_args(); root = Path(a.out_root); dd = Path(a.data_dir)
    leg = json.loads((dd / "legend.json").read_text()) if (dd / "legend.json").exists() else None
    if leg is None: sys.exit("data/he2010/legend.json missing")
    files = leg["files"]; miss = [k for k, f in files.items() if not (dd / f).exists()]
    if miss:
        sys.exit("STOP: missing digitised files " + ", ".join(f"{k}={files[k]}" for k in miss) +
                 f" in {dd}. Nothing is computed or fitted without the real files.")
    pub = leg["mapping_supplied_by_user_NOT_YET_CONFIRMED_BY_ASSISTANT"]["published_GLP1_AUE_0_24h_pmol_h_per_L"]
    cond = {"circle": ("Placebo run-in", None), "triangle_filled": ("Morning vildagliptin", pub["morning"]),
            "triangle_open": ("Evening vildagliptin", pub["evening"])}
    rows, data = [], {}
    for k, (lab, pv) in cond.items():
        d, notes, srt = read_xy(dd / files[k]); data[k] = d; s = descr(d)
        r = dict(curve=k, condition=lab, file=files[k], parsing="; ".join(notes), raw_order_monotone=srt, **s)
        if pv:
            m, sem = pv
            for col, name in (("aue_0_24_edge_extended_approx", "edge_ext"), ("auc_observed_window", "obs_window"), ("mean_x24", "mean_x24")):
                r[f"pub_AUE_mean"] = m; r["pub_AUE_SEM"] = sem
                r[f"rel_diff_{name}_pct"] = 100 * (s[col] - m) / m
                r[f"z_vs_pubSEM_{name}"] = (s[col] - m) / sem
        rows.append(r)
    df = pd.DataFrame(rows); (root / "results").mkdir(exist_ok=True); (root / "figures").mkdir(exist_ok=True)
    df.to_csv(root / "results/he2010_glp1_verification.csv", index=False)
    # ratio treated/placebo from time-averages over the COMMON observed window (raw trapezoid on each curve's own points
    # restricted to the common span; no interpolation of the curves themselves except at the two window edges)
    lo = max(d.t_h.min() for d in data.values()); hi = min(d.t_h.max() for d in data.values())
    def win_mean(d):
        t, y = d.t_h.values, d.glp1_pmolL.values
        tt = np.r_[lo, t[(t > lo) & (t < hi)], hi]; yy = np.interp(tt, t, y)         # edge values only
        return np.trapezoid(yy, tt) / (hi - lo)
    m = {k: win_mean(v) for k, v in data.items()}
    ratio = dict(window=[lo, hi], mean_placebo=m["circle"], mean_morning=m["triangle_filled"], mean_evening=m["triangle_open"],
                 ratio_morning=m["triangle_filled"] / m["circle"], ratio_evening=m["triangle_open"] / m["circle"])
    for kk in ("morning", "evening"):
        R = ratio[f"ratio_{kk}"]; ratio[f"implied_sD_times_mean_inhibition_{kk}"] = 1 - 1 / R
    out = dict(ratio_analysis=ratio, fit_performed=False,
               why_no_fit=("Autonomous 2-state model has no meal input or vildagliptin PK/PD; with a free S(t) the GLP-1 sub-model is "
                           "non-identifiable; GLP-1 data alone cannot validate the GLP-1-glucose model. Paired glucose (Fig. 3A) not digitised."),
               pub_values_status="GLP-1 AUE values supplied by the user; to be confirmed against the paper")
    json.dump(out, open(root / "results/he2010_glp1_summary.json", "w"), indent=1, default=float)
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    sty = {"circle": ("o", "none", "Placebo run-in (open circles)"), "triangle_filled": ("^", "k", "Morning dose (filled triangles)"),
           "triangle_open": ("^", "none", "Evening dose (open triangles)")}
    for k, d in data.items():
        mk, fc, lb = sty[k]; ax.plot(d.t_h, d.glp1_pmolL, "-", color="0.7", lw=0.6)
        ax.plot(d.t_h, d.glp1_pmolL, mk, mfc=fc, mec="k", ms=3.5, ls="none", label=lb)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Active GLP-1 (pmol/L)"); ax.legend(frameon=False, fontsize=6)
    for f in ("pdf", "png"): fig.savefig(root / f"figures/fig12_he2010_glp1_digitised.{f}", dpi=300, bbox_inches="tight")
    pd.set_option("display.width", 200); print(df.T.to_string()); print(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    main()
