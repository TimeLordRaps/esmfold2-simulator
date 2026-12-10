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

import numpy as np


@dataclass(frozen=True)
class PairwiseEnergy:
    """Pairwise energy from distogram bin logits.

    ``bins``: distance bin centers (Angstrom), shape (n_bins,).
    ``logits``: shape (L, L, n_bins). Energy of pair (i,j) at distance d is
    -log p_ij(d) with p from softmax over bins (linear interpolation in d
    is NOT used; energy is evaluated by soft assignment to bins, which is
    smooth in d and matches how distogram heads are typically consumed).
    """

    bins: np.ndarray
    logits: np.ndarray

    def __post_init__(self) -> None:
        bins = np.asarray(self.bins, dtype=np.float64)
        logits = np.asarray(self.logits, dtype=np.float64)
        if logits.ndim != 3 or logits.shape[0] != logits.shape[1]:
            raise ValueError("logits must have shape (L, L, n_bins)")
        if bins.shape != (logits.shape[2],):
            raise ValueError("bins must match the distogram bin count")
        if np.any(np.diff(bins) <= 0):
            raise ValueError("bins must be strictly increasing")
        object.__setattr__(self, "bins", bins)
        object.__setattr__(self, "logits", logits)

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

    def _energy_at_distances(self, d: np.ndarray) -> np.ndarray:
        # Soft assignment: energy(d) = -sum_b w_b(d) * logp_b, w from a
        # triangular kernel on bin centers (partition of unity on [b0, b_last],
        # clamped outside). Smooth, exact at bin centers.
        bins = self.bins
        logp = self._log_probs()
        # weights via linear interpolation basis
        idx = np.clip(np.searchsorted(bins, d) - 1, 0, len(bins) - 2)
        lo = bins[idx]
        hi = bins[idx + 1]
        frac = np.clip((d - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
        e_lo = -np.take_along_axis(logp, idx[..., None], axis=-1)[..., 0]
        e_hi = -np.take_along_axis(logp, (idx + 1)[..., None], axis=-1)[..., 0]
        return (1.0 - frac) * e_lo + frac * e_hi

    def total_energy(self, coords: np.ndarray) -> float:
        e = self.pair_energy(coords)
        iu = np.triu_indices(self.length, k=1)
        return float(e[iu].sum())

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


def chain_bond_energy(coords: np.ndarray, target: float = 3.8, weight: float = 10.0) -> float:
    """Harmonic penalty on sequential Cα–Cα distances (virtual bond ~3.8 Å).

    The distogram potential alone does not enforce chain connectivity under
    naive minimization (random-init seq distances drift to ~20 Å). This term
    is the standard fix: E_chain = weight * sum_i (d_{i,i+1} - target)^2.
    """
    coords = np.asarray(coords, dtype=np.float64)
    d = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
    return float(weight * np.sum((d - target) ** 2))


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
