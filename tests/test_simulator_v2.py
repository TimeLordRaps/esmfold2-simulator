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


def test_multichain_sequence_normalization_and_chain_break_gradient():
    from esmfold2_simulator.energy import chain_bond_energy, chain_bond_gradient, minimize_fast
    from esmfold2_simulator.simulator_v2 import compare_trajectories, normalize_sequence_input

    seq, lengths, breaks = normalize_sequence_input(["ACDE", "FGHIJ"])
    assert seq == "ACDEFGHIJ"
    assert lengths == (4, 5)
    assert breaks == (4,)

    with pytest.raises(ValueError, match="non-empty"):
        normalize_sequence_input(["ACDE", ""])

    rng = np.random.default_rng(1)
    coords = rng.normal(scale=5.0, size=(9, 3))
    e_with_break = chain_bond_energy(coords, target=3.8, weight=10.0, chain_breaks=breaks)
    e_no_break = chain_bond_energy(coords, target=3.8, weight=10.0, chain_breaks=None)
    assert e_with_break != pytest.approx(e_no_break)

    # Analytic chain_bond_gradient with chain_breaks matches central finite differences
    g_analytic = chain_bond_gradient(coords, target=3.8, weight=10.0, chain_breaks=breaks)
    eps = 1e-6
    g_fd = np.zeros_like(coords)
    for i in range(9):
        for c in range(3):
            p = coords.copy(); p[i, c] += eps
            ep = chain_bond_energy(p, target=3.8, weight=10.0, chain_breaks=breaks)
            p = coords.copy(); p[i, c] -= eps
            em = chain_bond_energy(p, target=3.8, weight=10.0, chain_breaks=breaks)
            g_fd[i, c] = (ep - em) / (2.0 * eps)
    assert np.allclose(g_analytic, g_fd, atol=1e-7)

    # minimize_fast runs cleanly with chain_breaks
    energy = _synthetic_energy(length=9)
    xf, trace = minimize_fast(energy, coords, steps=20, chain_weight=5.0, chain_breaks=breaks)
    assert xf.shape == (9, 3)
    assert trace[-1] <= trace[0]

    # compare_trajectories detects localized perturbation shift
    mut_coords = coords.copy()
    mut_coords[5] += np.array([2.0, 0.0, 0.0])
    pres = compare_trajectories(coords, mut_coords, wt_plddt=0.85, mut_plddt=0.82, chain_breaks=breaks)
    assert pres.ca_rmsd > 0.1
    assert pres.max_shift_residue == 5


def test_perturb_trajectory_requires_model():
    from esmfold2_simulator.simulator_v2 import perturb_trajectory

    with pytest.raises(ValueError, match="model_path"):
        perturb_trajectory("ACDE", "ACDF")
