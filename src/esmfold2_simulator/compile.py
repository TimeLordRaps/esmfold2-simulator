"""Compilation prep: gradient step of PairwiseEnergy as exact blocks.

The energy gradient w.r.t. coordinates is:
  dE/dx_i = sum_j dE_ij/dd_ij * (x_i - x_j)/d_ij
where dE_ij/dd is the derivative of the soft-assignment pair energy.
A gradient step x <- x - lr * grad is a linear map in x *given fixed
pair weights* w_ij = (dE_ij/dd)/d_ij evaluated at the current point --
i.e., one step of a linear dynamical system with state-dependent weights.
This module provides:
  - pair_weights(): the w_ij field at a given conformation (NumPy spec).
  - gradient_step_matrix(): the explicit (3L x 3L) matrix of one step.
Compilation into transformer blocks follows the CellSim contract
(ExactTransitionBlock with state-dependent operator = one block per step,
weights solved from w_ij at each step -- weight-compiled execution following
the Program-As-Weights paradigm of Zhang et al. (2026) / Lindner et al. (2023)
with the program counter being the step index). Full block compilation lands after
post-cutoff validation; this module pins the specification.
"""

from __future__ import annotations

import numpy as np

from .energy import PairwiseEnergy


def pair_weights(energy: PairwiseEnergy, coords: np.ndarray) -> np.ndarray:
    """w_ij = (dE_ij/dd_ij) / d_ij at ``coords``. Returns (L, L), zero diagonal."""
    coords = np.asarray(coords, dtype=np.float64)
    L = coords.shape[0]
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    # dE/dd via the soft-assignment derivative: E(d) piecewise linear in d
    # between bin centers, slope = -(logp_{k+1} - logp_k)/(b_{k+1}-b_k).
    bins = energy.bins
    logp = energy._log_probs()
    idx = np.clip(np.searchsorted(bins, d) - 1, 0, len(bins) - 2)
    lo = bins[idx]
    hi = bins[idx + 1]
    e_lo = -np.take_along_axis(logp, idx[..., None], axis=-1)[..., 0]
    e_hi = -np.take_along_axis(logp, (idx + 1)[..., None], axis=-1)[..., 0]
    slope = (e_hi - e_lo) / np.maximum(hi - lo, 1e-12)  # dE/dd
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(d > 1e-9, slope / np.maximum(d, 1e-12), 0.0)
    np.fill_diagonal(w, 0.0)
    return w


def gradient_step_matrix(
    energy: PairwiseEnergy,
    coords: np.ndarray,
    lr: float,
    chain_weight: float = 0.0,
    chain_target: float = 3.8,
) -> np.ndarray:
    """Explicit matrix M (3L x 3L) with vec(x_new) = M @ vec(x) for one step.

    grad_i = sum_j w_ij (x_i - x_j)  (+ chain term analogously on neighbors)
    x_new_i = x_i - lr * grad_i
    """
    coords = np.asarray(coords, dtype=np.float64)
    L = coords.shape[0]
    w = pair_weights(energy, coords)
    if chain_weight > 0:
        # chain term: 2*weight*(d_{i,i+1}-target)/d_{i,i+1} on sequential pairs
        dseq = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
        cw = 2.0 * chain_weight * (dseq - chain_target) / np.maximum(dseq, 1e-12)
        for i in range(L - 1):
            w[i, i + 1] += cw[i]
            w[i + 1, i] += cw[i]
    # M blocks: M_ii = I - lr*(sum_j w_ij) I ; M_ij = lr*w_ij I
    M = np.zeros((3 * L, 3 * L))
    row_sum = w.sum(axis=1)
    for i in range(L):
        M[3*i:3*i+3, 3*i:3*i+3] = (1.0 - lr * row_sum[i]) * np.eye(3)
        for j in range(L):
            if j != i and w[i, j] != 0.0:
                M[3*i:3*i+3, 3*j:3*j+3] = lr * w[i, j] * np.eye(3)
    return M


def compiled_minimize(
    energy: PairwiseEnergy,
    coords0: np.ndarray,
    steps: int = 100,
    lr: float = 0.02,
    chain_weight: float = 10.0,
) -> tuple[np.ndarray, list[float]]:
    """Minimize by repeated exact gradient-step matrices (specification of the compiled loop)."""
    coords = np.asarray(coords0, dtype=np.float64).copy()
    from .energy import chain_bond_energy

    def total(c):
        return energy.total_energy(c) + chain_bond_energy(c, 3.8, chain_weight)

    trace = [total(coords)]
    for _ in range(steps):
        M = gradient_step_matrix(energy, coords, lr, chain_weight=chain_weight)
        coords = (M @ coords.reshape(-1)).reshape(coords.shape)
        trace.append(total(coords))
    return coords, trace
