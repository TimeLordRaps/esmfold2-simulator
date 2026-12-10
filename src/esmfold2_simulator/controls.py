"""Negative controls for the energy-landscape simulator.

CellSim discipline: a claimed structure must beat controls that destroy
the signal while preserving the machinery. Two controls:

- ``shuffled_potential``: permute residue identities (rows/columns of the
  logits together). The potential's multiset of pair profiles is unchanged
  but their assignment to residue pairs is scrambled, so any recovered
  structure should collapse toward the MDS-of-noise baseline.
- ``random_potential``: fresh Gaussian logits with matched scale. No
  signal at all; the minimizer still runs, which is the point -- the
  metric gap between real and random is the evidence.
"""

from __future__ import annotations

import numpy as np

from .energy import PairwiseEnergy


def shuffled_potential(energy: PairwiseEnergy, seed: int = 0) -> PairwiseEnergy:
    """Permute residue labels of the potential (rows and columns jointly)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(energy.length)
    logits = energy.logits[np.ix_(perm, perm, np.arange(energy.logits.shape[2]))]
    weights = None
    if energy.weights is not None:
        weights = energy.weights[np.ix_(perm, perm)]
    return PairwiseEnergy(energy.bins, logits, weights)


def random_potential(
    energy: PairwiseEnergy, seed: int = 0, scale: float | None = None
) -> PairwiseEnergy:
    """Gaussian logits matched to the real potential's scale, symmetrized."""
    rng = np.random.default_rng(seed)
    if scale is None:
        scale = float(energy.logits.std())
    logits = rng.normal(0.0, scale, size=energy.logits.shape)
    logits = 0.5 * (logits + np.transpose(logits, (1, 0, 2)))
    return PairwiseEnergy(energy.bins, logits)


def confidence_weights(plddt_per_residue: np.ndarray) -> np.ndarray:
    """Per-pair weights from per-residue pLDDT: w_ij = sqrt(p_i * p_j).

    Pairs involving residues the checkpoint itself distrusts contribute
    less to the energy. pLDDT is expected in [0, 1] (or [0, 100], which
    is rescaled); values are clipped to [0, 1] after rescaling.
    """
    p = np.asarray(plddt_per_residue, dtype=np.float64).ravel()
    if p.size and p.max() > 1.0:
        p = p / 100.0
    p = np.clip(p, 0.0, 1.0)
    return np.sqrt(np.outer(p, p))
