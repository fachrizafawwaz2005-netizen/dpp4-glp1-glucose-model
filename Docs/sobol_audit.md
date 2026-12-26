# Audit of the first Sobol analysis (fig8c) - what was wrong, what was not

| Suspected problem | Test | Result |
|---|---|---|
| Equilibrium grid truncated at G=14 (G* can reach (R_G+rho)/mu ~ 70) | Same 2048 samples counted with the old and the corrected method | **No effect here**: both give P(bistable)=0.300, 0 disagreements, although 87% of samples had a theoretical bound above 14. The defect was latent, not numerically harmful in this range. Corrected anyway (log grid to G=100). |
| Output 'G of lowest equilibrium' is discontinuous | Regime fractions (+-50%): monostable-low 36%, bistable 31%, monostable-high 19%, monotone 14% | **Real problem.** When the low branch vanishes the output jumps to the high branch; Sobol variance of a bimodal jump is dominated by regime membership, and S_1 summed to only 0.72 with sample-size noise. Those G_low indices should not be reported as 'sensitivity of E1'. |
| Binary 'bistable' indicator | Sobol on a Bernoulli variable | Mathematically valid but measures probability of a regime; indices S_1<0 appeared (estimator noise). Replaced by P(bistable)+Wilson CI, Monte-Carlo filtering (KS) and PRCC of the margin. |
| '31% bistable' | 4 sampling schemes, N=8192 each | P(bistable) = 0.31 (+-50% linear), 0.67 (+-20%), 0.24 (x/div 2, log-uniform), 0.33 (+-50%, rho fixed). **The number is a property of the chosen box, not of the model**; it must not be quoted as 'robustness of bistability'. |
| Sampling method | Scrambled Sobol sequence, N power of 2 | Appropriate. Weakness is the range choice (not literature-based), and linear vs log sampling matters. |

New continuous output with well-defined Sobol indices: hysteresis width W = rho_max - rho_min (0 if no fold pair; 14% of samples).
rho does not enter rho(G), so S_T(rho)=0 exactly - a built-in correctness check that passed.
