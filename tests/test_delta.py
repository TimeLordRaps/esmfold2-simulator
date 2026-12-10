"""MSA-delta correction tests (CPU, synthetic potentials)."""

from __future__ import annotations

import numpy as np
import pytest

from esmfold2_simulator.delta import apply_delta, fast_correction, gate_alpha, msa_delta
from esmfold2_simulator.energy import PairwiseEnergy


def _potential(length: int = 6, seed: int = 0, shift: float = 0.0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 20.0, 12)
    pref = rng.uniform(3.0, 15.0, size=(length, length)) + shift
    pref = 0.5 * (pref + pref.T)
    logits = -((bins[None, None, :] - pref[:, :, None]) ** 2) / 4.0
    return PairwiseEnergy(bins, logits)


def test_msa_delta_is_difference() -> None:
    single = _potential(seed=0)
    msa = _potential(seed=0, shift=2.0)
    delta = msa_delta(msa, single)
    np.testing.assert_allclose(delta, msa.logits - single.logits)


def test_apply_delta_alpha_zero_recovers_base() -> None:
    base = _potential(seed=0)
    other = _potential(seed=1)
    corrected = apply_delta(base, other.logits - base.logits, alpha=0.0)
    np.testing.assert_allclose(corrected.logits, base.logits)


def test_apply_delta_alpha_one_recovers_target() -> None:
    base = _potential(seed=0)
    target = _potential(seed=1)
    corrected = apply_delta(base, target.logits - base.logits, alpha=1.0)
    np.testing.assert_allclose(corrected.logits, target.logits)


def test_fast_correction_combines() -> None:
    fast = _potential(seed=2)
    large_single = _potential(seed=0)
    large_msa = _potential(seed=0, shift=2.0)
    corrected = fast_correction(fast, large_msa, large_single, alpha=1.0)
    expected = fast.logits + (large_msa.logits - large_single.logits)
    np.testing.assert_allclose(corrected.logits, expected)


def test_incompatible_bins_rejected() -> None:
    a = _potential(seed=0)
    b = PairwiseEnergy(np.linspace(3.0, 21.0, 12), a.logits)
    with pytest.raises(ValueError):
        msa_delta(a, b)


def test_gate_alpha_single_sequence_is_zero() -> None:
    assert gate_alpha(plddt_mean=0.3, msa_depth=1) == 0.0


def test_gate_alpha_confident_target_is_zero() -> None:
    assert gate_alpha(plddt_mean=0.95, msa_depth=512) == 0.0


def test_gate_alpha_uncertain_deep_msa_positive() -> None:
    alpha = gate_alpha(plddt_mean=0.55, msa_depth=256)
    assert 0.0 < alpha <= 1.0


def test_gate_alpha_monotone_in_depth() -> None:
    alphas = [gate_alpha(plddt_mean=0.6, msa_depth=d) for d in (2, 8, 32, 128, 1024)]
    assert alphas == sorted(alphas)
