# Derivations for the rho-Hill DPP4-GLP-1-glucose model (A1-A5)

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
(Checked against sympy differentiation and central finite differences: max |diff| = 2.34e-09.)

## A5  Fold (saddle-node) conditions, analytic
Differentiating the equilibrium identity along the L-nullcline: with F(G;rho) = dG/dt|_(L=l(G)),
dF/dG = -H(G) rho'(G) at equilibria, and det J = J11 * dF/dG = (delta+k_D) H(G) rho'(G), H = G^n/(K_R^n+G^n).
Consequences (verified numerically, relative error 5.7e-14):
* det J > 0  <=>  rho'(G) > 0  (stable if also tr J < 0);  det J < 0  <=>  rho'(G) < 0 (always a saddle, never an unstable node);
* a saddle-node occurs where **rho'(G)=0**, i.e. G N'(G)(K_R^n+G^n) = n K_R^n N(G)                     (4)
  Clearing denominators at the baseline parameters gives a polynomial of degree 7 in G:
  `1062*G**7 + 944*G**6 + 32*G**5 - 50976*G**3 + 6208*G**2 + 21504*G + 5120`
  Its positive real roots are G = 0.81063828, 2.33822285.
  Substituting into (3) gives the bifurcation values:

| fold | G* | L* | rho* (analytic) | rho* (2-D bisection) | rho* (extended system) | non-zero eigenvalue |
|---|---|---|---|---|---|---|
| SN1 | 2.33822285 | 0.87554927 | 6.60387889 | 6.60387889 | 6.60387889 | -0.50176 |
| SN2 | 0.81063828 | 0.55963571 | 18.56036282 | 18.56036285 | 18.56036282 | -0.29174 |

Non-degeneracy: rho''(G*) = 3.7867 (SN1), -290.0005 (SN2), both non-zero; the other eigenvalue is
negative (trace<0), so each is a generic saddle-node (fold). Transversality holds since d(dG/dt)/d(rho) = H(G*) > 0.
No Hopf: on the whole equilibrium curve, max tr J over det J>0 is -0.3063 < 0.
