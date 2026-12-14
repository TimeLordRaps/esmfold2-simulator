# Fail-closed certification: INDETERMINATE instead of wrong answers

Local minimization finds *a* minimum, never provably *the* minimum.
`src/esmfold2_simulator/certificate.py` wraps minimization in a
certificate: rigorous lower bounds on the potential's global minimum.
A structure is returned only when its energy is within tolerance of a
lower bound; otherwise the result is **INDETERMINATE** with no coords —
the model says "I don't know" instead of returning a wrong fold.

## Bounds (all valid for the piecewise-linear-in-distance energy)

- **LB0 pairwise**: sum of per-pair minima. Geometry-free.
- **LB1 metric LP**: minimize Σ E_ij(d_ij) over distance matrices with
  triangle inequalities (no embeddability), E replaced by its convex
  envelope in d. HiGHS via scipy (sparse assembly; cvxpy took 520s,
  direct HiGHS 27s at L=76, identical value).
- **LB2 SDP**: Gram-matrix relaxation (PSD, rank dropped),
  d²_ij = G_ii + G_jj − 2G_ij, E enveloped convexly in d². CLARABEL.

The chain-bond term folds into all bounds exactly (convex in d;
enveloped in d² like any pair), so the certificate covers the full
minimized objective.

## Measured (ubiquitin, Fast potential, chain weight 10)

| Bound | Value | Gap to found minimum (5467.5) |
|---|---|---|
| LB0 pairwise | 3700.1 (+chain folded) | — |
| LB1 metric LP | 3726.7 (pairwise-only ref) | 562 |
| LB2 SDP | 5038.2 (chain folded) | **429** |

All bounds valid (LB ≤ E_found). At tol=1.0 the certificate correctly
returns INDETERMINATE: the SDP relaxation is not tight enough to
certify ubiquitin's minimum as global. That is the intended behavior —
fail-closed. Tightening the bound (rank-3-aware relaxations, cutting
planes from the found minimum) is the path to certification at small
tolerance; the gap itself is the honest, quantitative "how unsure".

## Scope of the guarantee

The certificate is about the *potential's* optimum, not correctness
vs experiment. A certified global minimum of a defective potential is
still wrong (10ED's third basin would certify if the bound were tight
— it is the potential's true global minimum). What certification
eliminates is the *silent* failure mode: returning a local minimum
while implying it is the answer. Combined with the energy diagnostic
(search vs potential partition), the simulator now has three honest
outputs: CERTIFIED (provably the potential's global min), a found
minimum with a quantified gap, or INDETERMINATE.

## Cost

LB0 instant; LB1 ~27s at L=76; LB2 ~50s at L=76 but >20min at L=172
(cvxpy/CLARABEL) — SDP cost is the current bottleneck at scale.
