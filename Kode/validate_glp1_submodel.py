#!/usr/bin/env python3
"""
Q5 pipeline for the digitised GLP-1 curves.  NO FITTING IS PERFORMED UNLESS ALL PRECONDITIONS ARE MET.

Usage:  python kode/validate_glp1_submodel.py  data/GLP1_circle.csv data/GLP1_triangle_open.csv data/GLP1_triangle_filled.csv

Step 1  verify files: two numeric columns (time h, GLP-1 pmol/L), monotone-sortable time, no NaN, counts/ranges
        compared with the values previously reported by the author (23/27/22 points, ranges ...).
Step 2  descriptive statistics on RAW points only (trapezoidal AUC, peak, time-average); interpolated grids are never
        treated as observations.
Step 3  refuses to fit unless data/legend.json (treatment identity taken from the ORIGINAL paper) exists.
        Even then only the GLP-1 sub-model (L equation with prescribed glucose) can be tested; the full two-state
        model needs paired glucose data, which must not be invented.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

REPORTED = {  # from the author's earlier summary (to be CHECKED, not trusted)
    "GLP1_circle": dict(n=23, tmin=0.430, tmax=23.058, ymin=2.729, ymax=6.273, peak=6.273, tpeak=1.140, auc=90.848, mean=4.015),
    "GLP1_triangle_open": dict(n=27, tmin=0.140, tmax=22.983, ymin=4.432, ymax=12.481, peak=12.481, tpeak=11.031, auc=185.330, mean=8.113),
    "GLP1_triangle_filled": dict(n=22, tmin=0.277, tmax=23.094, ymin=3.075, ymax=13.815, peak=13.815, tpeak=5.515, auc=174.580, mean=7.651)}


def load(path):
    df = pd.read_csv(path)
    num = df.select_dtypes("number")
    if num.shape[1] < 2:
        raise ValueError(f"{path}: need two numeric columns")
    d = num.iloc[:, :2].copy(); d.columns = ["t_h", "glp1_pmolL"]
    if d.isna().any().any():
        raise ValueError(f"{path}: NaN present")
    return d.sort_values("t_h").reset_index(drop=True)


def stats(d):
    t, y = d.t_h.values, d.glp1_pmolL.values
    auc = np.trapezoid(y, t); T = t[-1] - t[0]
    return dict(n=len(d), tmin=t[0], tmax=t[-1], ymin=y.min(), ymax=y.max(), peak=y.max(), tpeak=t[y.argmax()], auc=auc, mean=auc / T,
                duplicated_times=int(pd.Series(t).duplicated().sum()))


def main(paths):
    out = []
    for p in paths:
        key = Path(p).stem; d = load(p); s = stats(d); rep = REPORTED.get(key, {})
        row = dict(file=key, **s)
        for k, v in rep.items():
            row[f"reported_{k}"] = v; row[f"diff_{k}"] = s[k] - v
        out.append(row)
    df = pd.DataFrame(out); Path("results").mkdir(exist_ok=True); df.to_csv("results/glp1_data_verification.csv", index=False)
    print(df.T.to_string())
    leg = Path("data/legend.json")
    if not leg.exists():
        print("\nSTOP: data/legend.json (treatment identity from the original paper) is missing -> no model comparison performed.")
        return
    print("legend found; implement sub-model comparison here once the paper's protocol (dose, sampling, glucose input) is known.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("give the three CSV paths")
    main(sys.argv[1:])
