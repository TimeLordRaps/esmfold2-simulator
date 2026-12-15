"""Energy-landscape simulator over residue coordinates.

The distogram potential from ESMFold2 defines, for each residue pair
(i, j), a probability distribution over distances. Negative log-likelihood
under that distribution is a pairwise energy E_ij(d_ij). The full energy
is the sum over pairs; a structure is a minimum of E. A mutation changes
the potential (residue identity enters the checkpoint's pair representation),
and the structural response is the shift of the minimum -- a fixed point
of gradient descent on E, exactly analogous to CellSim's contractive
fixed point.

This module is the NumPy specification (step 1 of the Program-As-Weights
contract). Compilation into exact blocks (step 2) comes after the
specification is validated on measured structures (step 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PairwiseEnergy:
    """Pairwise energy from distogram bin logits.

    ``bins``: distance bin centers (Angstrom), shape (n_bins,).
    ``logits``: shape (L, L, n_bins). Energy of pair (i,j) at distance d is
    -log p_ij(d) with p from softmax over bins (linear interpolation in d
    is NOT used; energy is evaluated by soft assignment to bins, which is
    smooth in d and matches how distogram heads are typically consumed).
    ``weights``: optional per-pair multipliers, shape (L, L); only the
    upper triangle enters the total. Used e.g. to downweight pairs whose
    residues the checkpoint itself reports as low-confidence.
    """

    bins: np.ndarray
    logits: np.ndarray
    weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        bins = np.asarray(self.bins, dtype=np.float64)
        logits = np.asarray(self.logits, dtype=np.float64)
        if logits.ndim != 3 or logits.shape[0] != logits.shape[1]:
            raise ValueError("logits must have shape (L, L, n_bins)")
        if bins.shape != (logits.shape[2],):
            raise ValueError("bins must match the distogram bin count")
        if np.any(np.diff(bins) <= 0):
            raise ValueError("bins must be strictly increasing")
        weights = None
        if self.weights is not None:
            weights = np.asarray(self.weights, dtype=np.float64)
            if weights.shape != logits.shape[:2]:
                raise ValueError("weights must have shape (L, L)")
        object.__setattr__(self, "bins", bins)
        object.__setattr__(self, "logits", logits)
        object.__setattr__(self, "weights", weights)

    @property
    def length(self) -> int:
        return int(self.logits.shape[0])

    def _log_probs(self) -> np.ndarray:
        z = self.logits - self.logits.max(axis=-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        return logp

    def pair_energy(self, coords: np.ndarray) -> np.ndarray:
        """Per-pair energy at ``coords`` (L, 3). Returns (L, L) upper-triangular sum-ready."""
        coords = np.asarray(coords, dtype=np.float64)
        d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        return self._energy_at_distances(d)

    def _interp(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Segment index, clamped fraction, and per-segment slope of -logp."""
        bins = self.bins
        logp = self._log_probs()
        idx = np.clip(np.searchsorted(bins, d) - 1, 0, len(bins) - 2)
        lo = bins[idx]
        hi = bins[idx + 1]
        frac = np.clip((d - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
        e_lo = -np.take_along_axis(logp, idx[..., None], axis=-1)[..., 0]
        e_hi = -np.take_along_axis(logp, (idx + 1)[..., None], axis=-1)[..., 0]
        slope = (e_hi - e_lo) / np.maximum(hi - lo, 1e-12)
        # Outside [bins[0], bins[-1]] the clamped fraction makes the energy
        # constant in d, so the slope there is zero, not the segment slope.
        slope = np.where((d >= bins[0]) & (d <= bins[-1]), slope, 0.0)
        return idx, frac, slope

    def _energy_at_distances(self, d: np.ndarray) -> np.ndarray:
        # Soft assignment: energy(d) = -sum_b w_b(d) * logp_b, w from a
        # triangular kernel on bin centers (partition of unity on [b0, b_last],
        # clamped outside). Smooth, exact at bin centers.
        bins = self.bins
        logp = self._log_probs()
        idx = np.clip(np.searchsorted(bins, d) - 1, 0, len(bins) - 2)
        lo = bins[idx]
        hi = bins[idx + 1]
        frac = np.clip((d - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
        e_lo = -np.take_along_axis(logp, idx[..., None], axis=-1)[..., 0]
        e_hi = -np.take_along_axis(logp, (idx + 1)[..., None], axis=-1)[..., 0]
        return (1.0 - frac) * e_lo + frac * e_hi

    def _pair_weights(self) -> np.ndarray:
        if self.weights is None:
            return np.ones((self.length, self.length))
        return self.weights

    def total_energy(self, coords: np.ndarray) -> float:
        e = self.pair_energy(coords) * self._pair_weights()
        iu = np.triu_indices(self.length, k=1)
        return float(e[iu].sum())

    def analytic_gradient(self, coords: np.ndarray) -> np.ndarray:
        """Exact gradient of the piecewise-linear energy (upper triangle).

        Within a bin segment the energy is linear in d_ij with slope
        ``(e_hi - e_lo) / (b_hi - b_lo)``; outside the bin range the clamped
        fraction makes the slope zero. Chain rule through d_ij gives the
        coordinate gradient in one vectorized pass.
        """
        coords = np.asarray(coords, dtype=np.float64)
        diff = coords[:, None, :] - coords[None, :, :]
        d = np.linalg.norm(diff, axis=-1)
        _, _, slope = self._interp(d)
        slope = slope * self._pair_weights()
        iu = np.triu_indices(self.length, k=1)
        s = np.zeros_like(slope)
        s[iu] = slope[iu]
        s = s + s.T
        safe_d = np.maximum(d, 1e-12)
        coeff = s / safe_d
        grad = np.einsum("ij,ijk->ik", coeff, diff)
        return grad

    def gradient(self, coords: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Numerical gradient (central differences) -- specification only."""
        coords = np.asarray(coords, dtype=np.float64)
        grad = np.zeros_like(coords)
        for a in range(coords.shape[0]):
            for c in range(3):
                orig = coords[a, c]
                coords[a, c] = orig + eps
                e_plus = self.total_energy(coords)
                coords[a, c] = orig - eps
                e_minus = self.total_energy(coords)
                coords[a, c] = orig
                grad[a, c] = (e_plus - e_minus) / (2 * eps)
        return grad


def minimize_energy(
    energy: PairwiseEnergy,
    coords0: np.ndarray,
    steps: int = 200,
    lr: float = 0.05,
) -> tuple[np.ndarray, list[float]]:
    """Gradient descent to a local minimum. Returns (coords, energy trace)."""
    coords = np.asarray(coords0, dtype=np.float64).copy()
    trace = [energy.total_energy(coords)]
    for _ in range(steps):
        g = energy.gradient(coords)
        coords = coords - lr * g
        trace.append(energy.total_energy(coords))
    return coords, trace


def _chain_bond_mask(length: int, chain_breaks: Sequence[int] | None) -> np.ndarray:
    """Boolean mask of length ``length - 1``: True where (i, i+1) are covalently bonded."""
    mask = np.ones(max(0, length - 1), dtype=bool)
    if chain_breaks is not None:
        for brk in chain_breaks:
            b = int(brk)
            if 1 <= b < length:
                mask[b - 1] = False
    return mask


def chain_bond_gradient(
    coords: np.ndarray,
    target: float = 3.8,
    weight: float = 10.0,
    chain_breaks: Sequence[int] | None = None,
) -> np.ndarray:
    """Analytic gradient of :func:`chain_bond_energy`."""
    coords = np.asarray(coords, dtype=np.float64)
    grad = np.zeros_like(coords)
    if coords.shape[0] < 2:
        return grad
    mask = _chain_bond_mask(coords.shape[0], chain_breaks)
    diff = coords[1:] - coords[:-1]
    d = np.maximum(np.linalg.norm(diff, axis=-1), 1e-12)
    coeff = 2.0 * weight * (d - target) / d * mask
    contrib = coeff[:, None] * diff
    grad[1:] += contrib
    grad[:-1] -= contrib
    return grad


def minimize_fast(
    energy: PairwiseEnergy,
    coords0: np.ndarray,
    steps: int = 500,
    lr: float = 0.05,
    chain_weight: float = 0.0,
    chain_target: float = 3.8,
    optimizer: str = "adam",
    tol: float = 1e-7,
    chain_breaks: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Minimize with the analytic gradient (Adam or plain GD).

    ``chain_weight > 0`` adds the harmonic chain-bond term (omitting bonds
    across ``chain_breaks`` for multi-chain complexes). Returns
    (coords, total-energy trace) with the trace including the chain term
    when enabled. Stops early when the relative energy change per step
    falls below ``tol``.
    """
    if optimizer not in ("adam", "gd"):
        raise ValueError(f"unknown optimizer {optimizer!r}")
    coords = np.asarray(coords0, dtype=np.float64).copy()

    def total(c: np.ndarray) -> float:
        e = energy.total_energy(c)
        if chain_weight > 0:
            e += chain_bond_energy(c, chain_target, chain_weight, chain_breaks=chain_breaks)
        return e

    def grad(c: np.ndarray) -> np.ndarray:
        g = energy.analytic_gradient(c)
        if chain_weight > 0:
            g = g + chain_bond_gradient(c, chain_target, chain_weight, chain_breaks=chain_breaks)
        return g

    trace = [total(coords)]
    m = np.zeros_like(coords)
    v = np.zeros_like(coords)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        g = grad(coords)
        if optimizer == "adam":
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            m_hat = m / (1 - b1**step)
            v_hat = v / (1 - b2**step)
            coords = coords - lr * m_hat / (np.sqrt(v_hat) + eps)
        else:
            coords = coords - lr * g
        trace.append(total(coords))
        if tol > 0 and abs(trace[-2] - trace[-1]) <= tol * max(1.0, abs(trace[-2])):
            break
    return coords, trace


def chain_bond_energy(
    coords: np.ndarray,
    target: float = 3.8,
    weight: float = 10.0,
    chain_breaks: Sequence[int] | None = None,
) -> float:
    """Harmonic penalty on sequential Cα–Cα distances (virtual bond ~3.8 Å).

    The distogram potential alone does not enforce chain connectivity under
    naive minimization (random-init seq distances drift to ~20 Å). This term
    is the standard fix: E_chain = weight * sum_i (d_{i,i+1} - target)^2,
    skipping indices in ``chain_breaks`` for multi-chain complexes.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape[0] < 2:
        return 0.0
    mask = _chain_bond_mask(coords.shape[0], chain_breaks)
    d = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
    return float(weight * np.sum(((d - target) ** 2) * mask))


def minimize_with_chain(
    energy: PairwiseEnergy,
    coords0: np.ndarray,
    steps: int = 200,
    lr: float = 0.02,
    chain_weight: float = 10.0,
    chain_target: float = 3.8,
) -> tuple[np.ndarray, list[float]]:
    """Minimize distogram energy + chain-bond penalty (numerical gradient)."""
    coords = np.asarray(coords0, dtype=np.float64).copy()

    def total(c):
        return energy.total_energy(c) + chain_bond_energy(c, chain_target, chain_weight)

    trace = [total(coords)]
    eps = 1e-5
    for _ in range(steps):
        grad = np.zeros_like(coords)
        for a in range(coords.shape[0]):
            for cidx in range(3):
                orig = coords[a, cidx]
                coords[a, cidx] = orig + eps
                e_plus = total(coords)
                coords[a, cidx] = orig - eps
                e_minus = total(coords)
                coords[a, cidx] = orig
                grad[a, cidx] = (e_plus - e_minus) / (2 * eps)
        coords = coords - lr * grad
        trace.append(total(coords))
    return coords, trace


def perturb_mutation(
    energy_wt: PairwiseEnergy,
    energy_mut: PairwiseEnergy,
    coords_wt: np.ndarray,
    steps: int = 200,
    lr: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Structural response to a mutation: re-minimize under the mutant potential.

    Returns (mutant_coords, displacement) where displacement is per-residue
    ||x_mut - x_wt|| after aligning on the wild-type minimum (no rotation
    alignment -- caller aligns if needed; displacement here is in the
    wild-type frame, which is the frame the potential defines).
    """
    coords_mut, _ = minimize_energy(energy_mut, coords_wt, steps=steps, lr=lr)
    disp = np.linalg.norm(coords_mut - coords_wt, axis=-1)
    return coords_mut, disp


def perturb_mutation_fast(
    energy_mut: PairwiseEnergy,
    coords_wt: np.ndarray,
    steps: int = 500,
    lr: float = 0.05,
    chain_weight: float = 0.0,
    chain_target: float = 3.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Mutation response with the analytic-gradient minimizer.

    Returns (mutant_coords, per-residue displacement vs ``coords_wt``).
    """
    coords_mut, _ = minimize_fast(
        energy_mut, coords_wt, steps=steps, lr=lr,
        chain_weight=chain_weight, chain_target=chain_target,
    )
    disp = np.linalg.norm(coords_mut - coords_wt, axis=-1)
    return coords_mut, disp


def mutate_residue_profile(
    energy: PairwiseEnergy, residue: int, new_logits_row: np.ndarray
) -> PairwiseEnergy:
    """Return a copy of ``energy`` with one residue's pair profile replaced.

    ``new_logits_row`` has shape (L, n_bins): the mutant distogram profile
    of ``residue`` against every partner. The replacement is symmetrized
    (row and column), mirroring how a real re-extraction would change both.
    This is the CPU-only stand-in for re-running the checkpoint on a mutant
    sequence: it exercises the perturbation machinery without a GPU.
    """
    logits = energy.logits.copy()
    row = np.asarray(new_logits_row, dtype=np.float64)
    if row.shape != (energy.length, len(energy.bins)):
        raise ValueError("new_logits_row must have shape (L, n_bins)")
    logits[residue, :, :] = row
    logits[:, residue, :] = row
    weights = None if energy.weights is None else energy.weights.copy()
    return PairwiseEnergy(energy.bins, logits, weights)
