# Code for "Saddle-Node Bifurcation and Bistability in a Minimal DPP4-GLP-1-Glucose Model"

    pip install -r requirements.txt
    python kode/run_all.py          # regenerates figures/, results/, docs/derivations.md (about 2 minutes)

| Script | Purpose |
|---|---|
| dpp4_glp1_analysis.py | A1-A6: equilibria, Jacobian, rho(G) closed form, fold polynomial, bifurcation (analytic + 2 numerical methods), phase portrait, basins, kD scan, solver convergence |
| sensitivity_analysis.py | local +-10 % sensitivity (Fig. 8); its Sobol part is superseded |
| sensitivity_revised.py | corrected counting, regime classification, Sobol of hysteresis width in parameter space |
| group_space_analysis.py | final robustness in the 8 dimensionless groups, QSSA baseline, Herman-2006 consistency check |
| glp1_he2010_analysis.py | Q5: verification of the digitised GLP-1 curves of He et al. 2010 (needs data/he2010/*.csv; NOT part of run_all; never fits) |
| validate_glp1_submodel.py | Q5 pipeline for the digitised GLP-1 CSVs (NOT part of run_all; refuses to fit without data/legend.json) |
| topp_comparison.py | Q7: equation-level comparison with the Topp et al. 2000 model (CellML equations/parameters) |
| consistency_audit.py | checks numbers in latex/paper.tex against results/ and that all labels are referenced |
| audit_references.py | Q3 audit of literature/references_verified.bib and of citations in latex/paper.tex |

All model parameters are EXPLORATORY dimensionless values; nothing is calibrated to experimental data.
