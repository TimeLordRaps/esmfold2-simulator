"""Operator extraction stubs for ESMFold2.

Planned extraction targets (see README):
  1. Distogram potential: pairwise residue potential E_ij(d) from the
     distogram head -> energy function over coordinates.
  2. Confidence landscape: pLDDT/pTM scalar field -> foldability dynamics.
  3. Perturbation circuits: mutation/ligand response as fixed-point shift
     under the extracted potential, compiled via the CellSim contract
     (ReferenceCell -> exact block -> trace gate).

Nothing here is implemented yet; these stubs pin the interfaces so the
probe script and future operators share one contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DistogramPotential:
    """Pairwise potential extracted from an ESMFold2 distogram head.

    ``bins``: distance bin centers (Angstrom), shape (n_bins,).
    ``logits``: per-residue-pair bin logits, shape (L, L, n_bins).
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
        object.__setattr__(self, "bins", bins)
        object.__setattr__(self, "logits", logits)

    @property
    def length(self) -> int:
        return int(self.logits.shape[0])

    def expected_distance(self) -> np.ndarray:
        """Posterior mean distance per residue pair, shape (L, L)."""
        z = self.logits - self.logits.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)
        return p @ self.bins
