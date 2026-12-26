# Revised sensitivity / uncertainty plan (v2)

**Principle:** parameters are grouped by evidence class (see `literature/parameter_justification.csv`). Ranges are NEVER called physiological unless a verified source supports them.

1. **Local OAT +-10%** (done, `fig8` a-b): valid for equilibria and fold locations; report as elasticities.
2. **Class A (evidence-based, after choosing time unit = 1 min)**: delta+kD in [0.15,1.0] min^-1; kD share in [0.625, upper bound TBD]; mu in [0.011,0.021] min^-1. Sample these with the Class B/C parameters rescaled so that the *glucose equation* is expressed in the same time unit (rescaling the whole G-equation RHS by one factor leaves all nullclines, equilibria and folds unchanged; only rho and R_G, mu, beta change their numerical values).
3. **Class B/C (exploratory)**: separate robustness study. Ranges +-20% (local neighbourhood), +-50% and factor-2 log-uniform; report P(bistable) with Wilson CI for each, never a single number.
4. **Discontinuous outputs**: regime label (monostable-low / bistable / monostable-high / monotone). Use Monte-Carlo filtering (KS), classification-tree or PAWN/delta-moment-independent measures; do NOT report Sobol indices of the regime indicator or of 'lowest equilibrium'.
5. **Continuous outputs for Sobol**: hysteresis width W; fold locations rho_SN1, rho_SN2 *conditional on bistability* (use PRCC / Shapley or restrict the domain, since the support is not a product space); bistability margin m (PRCC).
6. **Convergence**: N = 2^11-2^13 base samples, bootstrap CIs (done), check S_1 sum and S_T >= S_1.
7. **Missing**: vary Hill coefficient n; add a structural-uncertainty check (alternative saturating feedback forms); calibrate classes A/B when digitised GLP-1 data and the source paper are available.
8. **Scripts**: `kode/sensitivity_revised.py` (done), future `kode/parameter_ranges.py`.
