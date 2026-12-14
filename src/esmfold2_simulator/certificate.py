"""Fail-closed certification for potential minimization.

Local minimization finds *a* minimum, never provably *the* minimum.
This module wraps minimization in a certificate: rigorous lower bounds
on the potential's global minimum energy. A structure is returned only
when its energy is within tolerance of a lower bound (certified global
optimum, up to tolerance); otherwise the result is INDETERMINATE --
the model says "I don't know" instead of returning a wrong fold.

Bounds (all valid for the piecewise-linear-in-distance energy):

- LB0 (per-pair): sum over pairs of min_d E_ij(d). Ignores geometry.
- LB1 (metric LP): minimize sum_ij E_ij(d_ij) subject to triangle
  inequalities on the distance matrix (no embeddability). LP via HiGHS.
- LB2 (SDP): minimize sum_ij E_ij(d_ij) subject to the Gram matrix
  G = X^T X being PSD with rank <= 3 relaxed away, d_ij^2 = G_ii + G_jj
  - 2 G_ij, and E_ij convexified by its convex envelope in d^2
  (piecewise-linear E in d becomes a convex function of d^2 only after
  enveloping; the envelope is a valid underestimator). SDP via CLARABEL.

The certificate gap is E_found - LB. Gap <= tol certifies the found
minimum is within tol of the global minimum. Note the certificate is
about the *potential's* optimum, not about correctness vs experiment:
a certified global minimum of a defective potential is still wrong
(10ED's third basin) -- but it is never *silently* wrong about which
basin it found.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .energy import PairwiseEnergy, chain_bond_energy, minimize_fast


@dataclass(frozen=True)
class Certificate:
    """Result of certified minimization."""

    status: str  # "CERTIFIED" or "INDETERMINATE"
    coords: np.ndarray | None  # None when INDETERMINATE
    energy: float  # energy of the best found minimum
    lower_bound: float  # best (largest) rigorous lower bound computed
    bound_name: str  # which bound achieved lower_bound
    gap: float  # energy - lower_bound
    tol: float


def _knot_energies(
    energy: PairwiseEnergy, chain_weight: float = 0.0, chain_target: float = 3.8
) -> np.ndarray:
    """E_ij at bin centers, shape (L, L, n_bins), optionally with the chain
    term folded into sequential pairs: E'_{i,i+1}(d) = E(d) + w(d-target)^2.
    The chain term is convex in d, so folding is exact for LB0/LB1; for LB2
    (envelope in d^2) the folded knots are enveloped like any other pair.
    """
    e = -energy._log_probs()
    if chain_weight > 0:
        add = chain_weight * (energy.bins - chain_target) ** 2
        idx = np.arange(energy.length - 1)
        e[idx, idx + 1] += add
        e[idx + 1, idx] += add
    return e


def _pair_minima(
    energy: PairwiseEnergy, chain_weight: float = 0.0, chain_target: float = 3.8
) -> np.ndarray:
    """Per-pair minimum of E_ij over d (exact: piecewise linear, min at a knot
    or at the clamped ends). Returns (L, L) with diagonal 0."""
    e = _knot_energies(energy, chain_weight, chain_target)
    # Outside [bins[0], bins[-1]] the pairwise energy is clamped to the end
    # values; the chain term grows quadratically, so the global per-pair min
    # is still attained at a bin center (or at d=target for chain pairs,
    # which lies inside the bin range).
    m = e.min(axis=-1)
    np.fill_diagonal(m, 0.0)
    return m


def lower_bound_pairwise(
    energy: PairwiseEnergy, chain_weight: float = 0.0, chain_target: float = 3.8
) -> float:
    """LB0: sum of per-pair minima (geometry-free)."""
    m = _pair_minima(energy, chain_weight, chain_target)
    iu = np.triu_indices(energy.length, k=1)
    w = energy._pair_weights()
    return float((m * w)[iu].sum())


def _lower_hull(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower convex hull of points (x, y), x increasing. Returns hull knots."""
    hx: list[float] = []
    hy: list[float] = []
    for xi, yi in zip(x, y):
        hx.append(float(xi))
        hy.append(float(yi))
        while len(hx) >= 3:
            x1, y1 = hx[-3], hy[-3]
            x2, y2 = hx[-2], hy[-2]
            x3, y3 = hx[-1], hy[-1]
            # middle point above line (x1,y1)-(x3,y3) -> not on lower hull
            y_mid = y1 + (y3 - y1) * (x2 - x1) / (x3 - x1)
            if y2 >= y_mid - 1e-12:
                hx.pop(-2)
                hy.pop(-2)
            else:
                break
    return np.array(hx), np.array(hy)


def _envelope_constraints(cons, t_p, var_p, xs, ys):
    """Append t_p >= envelope segment lines for convex envelope of (xs, ys).

    For a convex piecewise-linear envelope, each segment line extended lies
    below the envelope everywhere (convexity), so the constraints are valid
    globally. Also t_p >= min(ys) covers the clamped exterior.
    """
    hull_x, hull_y = _lower_hull(xs, ys)
    for k in range(len(hull_x) - 1):
        slope = (hull_y[k + 1] - hull_y[k]) / (hull_x[k + 1] - hull_x[k])
        cons.append(t_p >= slope * var_p + (hull_y[k] - slope * hull_x[k]))
    cons.append(t_p >= float(np.min(ys)))


def lower_bound_metric_lp(
    energy: PairwiseEnergy, chain_weight: float = 0.0, chain_target: float = 3.8
) -> float:
    """LB1: LP over distance matrices with triangle inequalities.

    Variables d_ij (upper triangle) and epigraph t_p. Objective
    sum_ij w_ij * t_p with t_p >= convex-envelope segment lines of E_ij
    in d (valid underestimator). Constraints: d_ik <= d_ij + d_jk for
    all triples. Solved directly with HiGHS via scipy (sparse assembly;
    cvxpy canonicalization of ~10^5 constraints is minutes-slow).
    """
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    L = energy.length
    bins = energy.bins
    knots = _knot_energies(energy, chain_weight, chain_target)  # (L,L,B)
    w = energy._pair_weights()
    iu = np.triu_indices(L, k=1)
    n_pairs = len(iu[0])
    pidx = -np.ones((L, L), dtype=int)
    pidx[iu] = np.arange(n_pairs)
    pidx[(iu[1], iu[0])] = np.arange(n_pairs)

    # variable layout: [d (n_pairs), t (n_pairs)]
    n_var = 2 * n_pairs
    rows: list[tuple[int, int, float]] = []  # (row, col, val) for A_ub x <= b_ub
    rhs: list[float] = []

    def add_row(entries, bound):
        r = len(rhs)
        for c, v in entries:
            rows.append((r, c, v))
        rhs.append(bound)

    # envelope constraints: -t_p + slope * d_p <= -intercept
    for p in range(n_pairs):
        i, j = int(iu[0][p]), int(iu[1][p])
        hull_x, hull_y = _lower_hull(bins, knots[i, j])
        for k in range(len(hull_x) - 1):
            slope = (hull_y[k + 1] - hull_y[k]) / (hull_x[k + 1] - hull_x[k])
            intercept = hull_y[k] - slope * hull_x[k]
            add_row([(n_pairs + p, -1.0), (p, slope)], -intercept)
        add_row([(n_pairs + p, -1.0)], -float(knots[i, j].min()))
    # triangle inequalities: d_ik - d_ij - d_jk <= 0 (and permutations)
    for i in range(L):
        for j in range(i + 1, L):
            for k in range(j + 1, L):
                dij = int(pidx[i, j])
                dik = int(pidx[i, k])
                djk = int(pidx[j, k])
                add_row([(dik, 1.0), (dij, -1.0), (djk, -1.0)], 0.0)
                add_row([(dij, 1.0), (dik, -1.0), (djk, -1.0)], 0.0)
                add_row([(djk, 1.0), (dij, -1.0), (dik, -1.0)], 0.0)
    n_rows = len(rhs)
    A = lil_matrix((n_rows, n_var))
    for r, c, v in rows:
        A[r, c] = v
    c_obj = np.zeros(n_var)
    c_obj[n_pairs:] = w[iu]
    bounds = [(0.0, None)] * n_pairs + [(None, None)] * n_pairs
    res = linprog(c_obj, A_ub=A.tocsr(), b_ub=np.array(rhs), bounds=bounds, method="highs")
    if not res.success or res.fun is None or not np.isfinite(res.fun):
        return lower_bound_pairwise(energy, chain_weight, chain_target)
    return float(res.fun)


def lower_bound_sdp(
    energy: PairwiseEnergy, chain_weight: float = 0.0, chain_target: float = 3.8
) -> float:
    """LB2: SDP relaxation in squared distances with convex envelopes in d^2.

    Variables: Gram matrix G (PSD, L x L). d_ij^2 = G_ii + G_jj - 2 G_ij.
    E_ij(d) is enveloped by its convex envelope as a function of u = d^2
    (greatest convex underestimator over u in [bins[0]^2, bins[-1]^2],
    plus the global per-pair min outside). Minimize sum of envelopes.
    Rank constraint dropped -> valid lower bound.
    """
    import cvxpy as cp

    L = energy.length
    bins = energy.bins
    knots = _knot_energies(energy, chain_weight, chain_target)
    w = energy._pair_weights()
    iu = np.triu_indices(L, k=1)
    n_pairs = len(iu[0])

    G = cp.Variable((L, L), symmetric=True)
    u = cp.Variable(n_pairs)  # squared distances
    t = cp.Variable(n_pairs)
    cons = [G >> 0]
    for p in range(n_pairs):
        i, j = int(iu[0][p]), int(iu[1][p])
        cons.append(u[p] == G[i, i] + G[j, j] - 2 * G[i, j])
    u2 = bins ** 2
    for p in range(n_pairs):
        i, j = int(iu[0][p]), int(iu[1][p])
        _envelope_constraints(cons, t[p], u[p], u2, knots[i, j])
    wvec = w[iu]
    prob = cp.Problem(cp.Minimize(wvec @ t), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.value is None or not np.isfinite(prob.value):
        return lower_bound_pairwise(energy, chain_weight, chain_target)
    return float(prob.value)


def certified_minimize(
    energy: PairwiseEnergy,
    coords0: np.ndarray,
    tol: float = 1.0,
    steps: int = 800,
    chain_weight: float = 10.0,
    use_lp: bool = True,
    use_sdp: bool = True,
) -> Certificate:
    """Minimize, then certify. Returns CERTIFIED only if the found minimum's
    energy is within ``tol`` of a rigorous lower bound; else INDETERMINATE
    with coords=None (fail-closed: never return an uncertified structure).

    The chain term (when enabled) is folded into the bounds exactly, so
    the certificate covers the full minimized objective.
    """
    coords, _ = minimize_fast(
        energy, coords0, steps=steps, lr=0.05, chain_weight=chain_weight
    )
    e_found = energy.total_energy(coords)
    if chain_weight > 0:
        e_found += chain_bond_energy(coords, 3.8, chain_weight)
    bounds = [("pairwise", lower_bound_pairwise(energy, chain_weight))]
    if use_lp:
        bounds.append(("metric_lp", lower_bound_metric_lp(energy, chain_weight)))
    if use_sdp:
        bounds.append(("sdp", lower_bound_sdp(energy, chain_weight)))
    name, lb = max(bounds, key=lambda kv: kv[1])
    gap = e_found - lb
    if gap <= tol:
        return Certificate("CERTIFIED", coords, e_found, lb, name, gap, tol)
    return Certificate("INDETERMINATE", None, e_found, lb, name, gap, tol)
