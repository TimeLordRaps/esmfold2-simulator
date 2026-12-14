"""Tests for fail-closed certified minimization (certificate.py)."""

import numpy as np
import pytest

from esmfold2_simulator.certificate import (
    certified_minimize,
    lower_bound_metric_lp,
    lower_bound_pairwise,
    lower_bound_sdp,
)
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, fix_handedness


def _toy_potential(L=12, seed=0):
    """Synthetic distogram potential with a known-ish ground truth: logits
    peaked at the distances of a random compact configuration."""
    rng = np.random.default_rng(seed)
    x_true = np.cumsum(rng.normal(0, 3.8, size=(L, 3)), axis=0)
    d_true = np.linalg.norm(x_true[:, None, :] - x_true[None, :, :], axis=-1)
    bins = np.linspace(2.0, 22.0, 64)
    logits = -0.5 * ((bins[None, None, :] - d_true[:, :, None]) / 1.5) ** 2
    return PairwiseEnergy(bins, logits), x_true, bins


def _expected(pot):
    z = pot.logits - pot.logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return p @ pot.bins


def test_bounds_valid_and_ordered():
    pot, x_true, _ = _toy_potential()
    e_true = pot.total_energy(x_true)
    lb0 = lower_bound_pairwise(pot)
    lb1 = lower_bound_metric_lp(pot)
    lb2 = lower_bound_sdp(pot)
    # all bounds must be <= energy at any configuration (rigorous)
    assert lb0 <= e_true + 1e-6
    assert lb1 <= e_true + 1e-6
    assert lb2 <= e_true + 1e-6
    # stronger relaxations should not be weaker (up to solver tolerance)
    assert lb1 >= lb0 - 1e-6
    assert lb2 >= lb0 - 1e-6


def test_chain_folding_raises_bound():
    pot, _, _ = _toy_potential()
    lb_plain = lower_bound_pairwise(pot, chain_weight=0.0)
    lb_chain = lower_bound_pairwise(pot, chain_weight=10.0)
    # chain term is nonnegative and folded in -> bound can only rise
    assert lb_chain >= lb_plain - 1e-9


def test_fail_closed_indeterminate():
    pot, _, _ = _toy_potential()
    exp = _expected(pot)
    x0, _ = fix_handedness(classical_mds(exp), exp)
    cert = certified_minimize(pot, x0, tol=1e-9, steps=300, chain_weight=0.0,
                              use_lp=False, use_sdp=False)
    # with an unattainable tolerance the model must refuse to return coords
    assert cert.status == "INDETERMINATE"
    assert cert.coords is None
    assert cert.gap > 1e-9


def test_certified_with_generous_tol():
    pot, _, _ = _toy_potential()
    exp = _expected(pot)
    x0, _ = fix_handedness(classical_mds(exp), exp)
    cert = certified_minimize(pot, x0, tol=1e12, steps=300, chain_weight=0.0,
                              use_lp=False, use_sdp=False)
    assert cert.status == "CERTIFIED"
    assert cert.coords is not None
    assert cert.coords.shape == x0.shape


def test_certificate_energy_matches_minimizer():
    pot, _, _ = _toy_potential()
    exp = _expected(pot)
    x0, _ = fix_handedness(classical_mds(exp), exp)
    xf, _ = minimize_fast(pot, x0, steps=300, lr=0.05, chain_weight=0.0)
    cert = certified_minimize(pot, x0, tol=1e12, steps=300, chain_weight=0.0,
                              use_lp=False, use_sdp=False)
    assert cert.energy == pytest.approx(pot.total_energy(xf), rel=1e-9)
