# DPP4-GLP-1-glucose rho-Hill model: phase-plane, bifurcation and robustness analysis

Code, results and manuscript source for the paper *"Saddle-Node Bifurcation and Bistability in a Minimal DPP4-GLP-1-Glucose Model: Phase-Plane Analysis and Robustness"* (author: F. Fawwaz, Universitas Gadjah Mada).

**Important scope notes.** All model parameters are *exploratory and dimensionless*; nothing is calibrated to experimental data. The Hill feedback is phenomenological. Molecular-docking scores (in `docking/`) are not used to set any ODE parameter and are not evidence of DPP4 inhibition.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # or requirements-lock.txt for the exact versions used
python kode/run_all.py                                 # ~1-2 min: regenerates figures/ and results/ and runs the consistency audits
cd latex && latexmk -pdf paper.tex                     # optional: rebuild the paper (IEEEtran class and bst included)
```
Requires Python >= 3.10 (tested with 3.12). The LaTeX step needs a TeX distribution.

## Layout
| Path | Content |
|---|---|
| `kode/dpp4_glp1_analysis.py` | equilibria, Jacobian, closed-form rho(G), fold polynomial, bifurcation (analytic + 2 numerical methods), phase portrait, basins, kD scan, solver convergence (Figs. 1-6) |
| `kode/sensitivity_analysis.py`, `sensitivity_revised.py`, `group_space_analysis.py` | local and global sensitivity, 8 dimensionless groups, QSSA baseline, Herman-2006 consistency check (Figs. 7-8) |
| `kode/topp_comparison.py` | equation-level comparison with the Topp et al. 2000 model (Fig. 9) |
| `kode/audit_references.py`, `consistency_audit.py` | bibliography audit; checks numbers in `latex/paper.tex` against `results/` |
| `kode/glp1_he2010_analysis.py` | pipeline for digitised GLP-1 curves of He et al. 2010; **needs data files that are not included** (see `data/he2010/`); never fits |
| `results/`, `figures/` | regenerated tables (CSV/JSON) and figures (PDF/PNG) |
| `latex/` | manuscript source, bibliography, figures, IEEEtran files |
| `literature/` | verified bibliography and literature/evidence tables |
| `docs/` | derivations and audit notes |
| `docking/` | original docking notebook (AutoDock Vina workflow); unchanged |
| `paper/paper.pdf` | compiled manuscript |

## Known limitations
* No calibration to time-series data; the digitised GLP-1 curves of He et al. (2010) are not part of this repository.
* Sampling ranges for parameter classes B/C are exploratory, not literature-based.
* Journal quartiles of the cited works have not been verified.

## License and citation
MIT (see `LICENSE`). See `CITATION.cff`; a Zenodo DOI is created on the first GitHub release.
