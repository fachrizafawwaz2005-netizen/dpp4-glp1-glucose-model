# Q5 - experimental data: status, preliminary arithmetic, identifiability (He et al. 2010)

## 1. What is VERIFIED (by the assistant, from PMC/PubMed/publisher records, 2026-12-22)
* Source: He YL, Valencia J, Zhang Y, Schwartz SL, Ligueros-Saylan M, Foley J, Dole WP. Br J Clin Pharmacol 2010;70(1):34-42, doi 10.1111/j.1365-2125.2010.03652.x (PMC2909805).
* Design: randomised, double-blind, crossover; 48 randomised; vildagliptin 100 mg before breakfast or before dinner for 28 days, then crossover; sampling on days -1, 28, 56.
  Analysed n = 38 per active regimen; placebo run-in n = 40 (Table 3) or 45 (Fig. 3 legend).
* DPP-4 inhibition >80 % for 15.5 h post-dose; active GLP-1 increased vs placebo.
* Glucose AUE(0,24 h), mg/dl*h (mean +- SEM): run-in 5540 +- 264; morning 5136 +- 271; evening 4870 +- 241 (Table 3).
* **Paired glucose exists in the same paper**: Fig. 3A (mean glucose profiles; B insulin; C glucagon) for the same three conditions. My earlier statement that paired glucose "is not known to exist" is withdrawn.

## 2. What was SUPPLIED BY THE USER and is NOT yet confirmed by the assistant
* Fig. 2B legend: open circles = placebo run-in; filled triangles = morning dose; open triangles = evening dose.
* GLP-1 AUE(0,24 h): morning 187 +- 12, evening 196 +- 14 pmol*h/L (SEM assumed).
* Files named by the user: he2010_glp1_circle_clean.csv, GLP1_triangle_filled(1).csv, GLP1_triangle_open.csv.

## 3. What was NOT done (reason)
The three CSV files were **not present in the assistant's file system** in this session (the upload folder contains only the notebook and two PDFs), so
no parsing check, digitisation check against Fig. 2B, statistic or comparison with the published AUE was computed. Nothing was fitted.
`kode/glp1_he2010_analysis.py` does all of it on the real files (tested only on synthetic files in a temporary directory; no synthetic number is stored anywhere in results/).
Put the files in `data/he2010/` (names as in `legend.json`) and run `python kode/glp1_he2010_analysis.py`.

## 4. Preliminary arithmetic from the author's EARLIER summary (not recomputed from CSV; treat as a to-do check, not a result)
| curve (assumed condition) | window (h) | observed-window AUC | time-mean | mean x 24 h | published AUE(0,24 h) | relative difference |
|---|---|---|---|---|---|---|
| open circles (run-in) | 0.430-23.058 | 90.85 | 4.015 | 96.4 | - | - |
| filled triangles (morning) | 0.277-23.094 | 174.58 | 7.651 | 183.6 | 187 +- 12 | -1.8 % (observed-window AUC itself: -6.6 %) |
| open triangles (evening) | 0.140-22.983 | 185.33 | 8.113 | 194.7 | 196 +- 14 | -0.7 % (observed-window AUC itself: -5.4 %) |
The observed-window AUC is smaller than AUE(0,24 h) mainly because ~1.2 h at the edges is not digitised; this must not be called a discrepancy with the paper.
Time-mean x 24 h is only a crude stand-in for the edge-extended AUE. Treated/placebo ratio of means: morning 1.91, evening 2.02.
(The run-in curve may be a different sample size than the treated ones; and published AUE are means of individual AUEs.)

## 5. Identifiability - what a GLP-1-only comparison can and cannot do
* Model GLP-1 equation: dL/dt = S(t) - (delta + kD(t)) L. The autonomous Eq. (1) has constant alpha and no meals; the trial is meal-driven over 24 h and vildagliptin inhibition changes in time. With S(t) free, any curve is fitted exactly -> non-identifiable, so **no fit is run**.
* Identifiable: because GLP-1 relaxes in minutes (half-life ~1-2 min), the time-averaged treated/placebo ratio is ~ 1/(1 - s_D * i_mean) if secretion is unchanged (s_D = DPP4 share, i_mean = mean fractional inhibition). Only the product s_D*i_mean is identifiable from GLP-1 alone.
  Example (arithmetic only): ratio 2.0 -> product 0.50; ratio 1.91 -> 0.48. Separating s_D requires the trial's DPP-4 activity time course (not digitised).
* Full two-state model: **not validated by GLP-1 data**. A test of the glucose equation would need the paired glucose curves of Fig. 3A (to be digitised), meal inputs, and insulin; the model has no insulin, so such a comparison would test only the lumped incretin clearance term.

## 6. Validated vs unvalidated (as of this version)
| Item | Status |
|---|---|
| Source paper identity, design, glucose AUE values | verified (records) |
| Symbol-to-treatment mapping, GLP-1 AUE 187/196 | user-supplied, unconfirmed |
| Digitised GLP-1 curves vs Fig. 2B | NOT checked (files unavailable) |
| Observed-window AUC / AUE comparison | NOT computed (preliminary arithmetic only, section 4) |
| DPP4 structure of the GLP-1 equation (ratio test) | NOT performed |
| Two-state GLP-1-glucose model | NOT validated (no paired glucose digitised; model lacks meals, insulin, drug PK/PD) |
| Consistency with a published summary result (Herman 2006) | done: model x1.65 vs >=2 (rel. error -17.5 %) at baseline share 0.625 |
