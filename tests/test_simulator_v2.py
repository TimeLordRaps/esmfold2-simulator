"""Tests for the v2 sampler-as-simulator fail-closed contract.

The sampler itself needs the GPU checkpoint and is covered by measured
runs (SAMPLER_V2.md); these tests pin the CPU-side contract: mode
validation, fail-closed withholding, and the minimize+certify path on a
synthetic potential.
"""

import numpy as np
import pytest

from esmfold2_simulator import PairwiseEnergy, simulate_v2
from esmfold2_simulator.simulator_v2 import DEFAULT_SAMPLING_STEPS


def _synthetic_energy(length: int = 12, n_bins: int = 8, seed: int = 0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 22.0, n_bins)
    logits = rng.normal(size=(length, length, n_bins))
    logits = 0.5 * (logits + logits.transpose(1, 0, 2))
    return PairwiseEnergy(bins=bins, logits=logits)


def test_default_steps_at_measured_knee():
    # Knee measured at 12-16 steps (flat to 60); default must sit in it.
    assert 12 <= DEFAULT_SAMPLING_STEPS <= 16


def test_unknown_mode_raises():
    energy = _synthetic_energy()
    with pytest.raises(ValueError, match="unknown mode"):
        simulate_v2("ACDE", energy, mode="bogus")


def test_sample_mode_requires_model():
    energy = _synthetic_energy()
    with pytest.raises(ValueError, match="model_path"):
        simulate_v2("ACDE", energy, mode="sample")


def test_sample_then_certify_requires_model():
    energy = _synthetic_energy()
    with pytest.raises(ValueError, match="model_path"):
        simulate_v2("ACDE", energy, mode="sample_then_certify")


def test_minimize_then_certify_is_fail_closed():
    energy = _synthetic_energy()
    result = simulate_v2("A" * energy.length, energy, mode="minimize_then_certify", tol=1.0)
    assert result.status in ("CERTIFIED", "INDETERMINATE")
    if result.status == "INDETERMINATE":
        assert result.coords is None
    else:
        assert result.coords is not None
        assert result.certificate is not None
        assert result.certificate.gap <= 1.0
