"""MSA-delta correction: turn the single-sequence Fast model into an
MSA-conditioned simulator by logit arithmetic in distogram space.

Two deltas, in increasing order of deployment ambition:

1. ``msa_delta`` (within-model, scientifically clean): for the *large*
   model, ``logits_large_MSA - logits_large_single``. Same architecture,
   same head, same binning -- the difference isolates the MSA contribution
   and nothing else.
2. ``fast_correction`` (deployment): apply that delta to the *Fast*
   model's logits, ``logits_fast + alpha * delta``. If the Fast and large
   distogram heads share binning (to be verified at extraction time), the
   corrected potential is an MSA-conditioned energy built from a
   single-sequence forward pass plus a precomputed delta.

``alpha`` is the gate: alpha=0 recovers the Fast/single-sequence
potential, alpha=1 fully applies the MSA correction. The hypothesis to
test on held-out structures is that optimal alpha grows with MSA depth
and with Fast-model uncertainty (low pLDDT), and is ~0 for easy targets
where the delta is mostly noise. ``gate_alpha`` encodes that prior as a
starting point, not a fitted result.

All of this is output-space (distogram logits), so it is agnostic to
whether the two checkpoints share internal embedding dimensions. An
embedding-space variant (injecting a pair-representation delta into the
Fast trunk) is only meaningful if the trunks are dimensionally aligned;
that is an extraction-time probe, not an assumption here.
"""

from __future__ import annotations

import numpy as np

from .energy import PairwiseEnergy


def _check_compatible(a: PairwiseEnergy, b: PairwiseEnergy) -> None:
    if a.logits.shape != b.logits.shape:
        raise ValueError(f"logits shapes differ: {a.logits.shape} vs {b.logits.shape}")
    if not np.allclose(a.bins, b.bins):
        raise ValueError("bin centers differ; logit arithmetic across heads is invalid")


def msa_delta(large_msa: PairwiseEnergy, large_single: PairwiseEnergy) -> np.ndarray:
    """Within-large-model MSA delta in distogram-logit space, shape (L, L, B)."""
    _check_compatible(large_msa, large_single)
    return large_msa.logits - large_single.logits


def apply_delta(
    base: PairwiseEnergy, delta: np.ndarray, alpha: float = 1.0
) -> PairwiseEnergy:
    """Return ``base`` with logits shifted by ``alpha * delta``."""
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != base.logits.shape:
        raise ValueError(f"delta shape {delta.shape} != logits shape {base.logits.shape}")
    weights = None if base.weights is None else base.weights.copy()
    return PairwiseEnergy(base.bins, base.logits + alpha * delta, weights)


def fast_correction(
    fast_single: PairwiseEnergy,
    large_msa: PairwiseEnergy,
    large_single: PairwiseEnergy,
    alpha: float = 1.0,
) -> PairwiseEnergy:
    """Fast logits corrected by the large model's within-model MSA delta."""
    _check_compatible(fast_single, large_msa)
    return apply_delta(fast_single, msa_delta(large_msa, large_single), alpha)


def direct_large_potential(large_msa: PairwiseEnergy) -> PairwiseEnergy:
    """The MSA-conditioned potential taken directly from the large model.

    No Fast involvement: extract once with an MSA, simulate on CPU.
    This is the reference the delta correction must approach to be
    worth anything.
    """
    weights = None if large_msa.weights is None else large_msa.weights.copy()
    return PairwiseEnergy(large_msa.bins, large_msa.logits.copy(), weights)


def gate_alpha(
    plddt_mean: float,
    msa_depth: int,
    *,
    plddt_full: float = 0.85,
    depth_full: int = 64,
) -> float:
    """Prior gate in [0, 1]: trust the MSA delta more when the single-
    sequence model is uncertain (low pLDDT) and the MSA is deep.

    alpha = uncertainty * depth_factor, where uncertainty ramps from 0 at
    ``plddt_full`` to 1 at pLDDT 0.5, and depth_factor saturates as
    depth / (depth + depth_full). A starting prior for the alpha sweep,
    to be replaced by fitted values on held-out structures.
    """
    if msa_depth <= 1:
        return 0.0
    uncertainty = float(np.clip((plddt_full - plddt_mean) / max(plddt_full - 0.5, 1e-9), 0.0, 1.0))
    depth_factor = msa_depth / (msa_depth + depth_full)
    return float(np.clip(uncertainty * depth_factor * 2.0, 0.0, 1.0))
