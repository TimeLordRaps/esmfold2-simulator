"""Compilation specification tests: matrix step == numerical gradient step."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.compile import compiled_minimize, gradient_step_matrix, pair_weights
from esmfold2_simulator.energy import PairwiseEnergy, minimize_with_chain


def _synthetic_potential(length: int, seed: int = 0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 20.0, 18)
    pref = rng.uniform(3.0, 15.0, size=(length, length))
    pref = 0.5 * (pref + pref.T)
    logits = -((bins[None, None, :] - pref[:, :, None]) ** 2) / 4.0
    return PairwiseEnergy(bins, logits)


def test_gradient_step_matrix_matches_numerical() -> None:
    pot = _synthetic_potential(6)
    rng = np.random.default_rng(1)
    coords = rng.normal(scale=5.0, size=(6, 3))
    lr = 0.01
    M = gradient_step_matrix(pot, coords, lr, chain_weight=0.0)
    stepped = (M @ coords.reshape(-1)).reshape(coords.shape)
    # numerical gradient step
    eps = 1e-5
    grad = np.zeros_like(coords)
    for a in range(6):
        for c in range(3):
            orig = coords[a, c]
            coords[a, c] = orig + eps
            e_plus = pot.total_energy(coords)
            coords[a, c] = orig - eps
            e_minus = pot.total_energy(coords)
            coords[a, c] = orig
            grad[a, c] = (e_plus - e_minus) / (2 * eps)
    expected = coords - lr * grad
    np.testing.assert_allclose(stepped, expected, atol=1e-3)


def test_compiled_minimize_decreases_energy() -> None:
    pot = _synthetic_potential(8)
    rng = np.random.default_rng(1)
    coords0 = rng.normal(scale=5.0, size=(8, 3))
    coords, trace = compiled_minimize(pot, coords0, steps=30, lr=0.02)
    assert trace[-1] < trace[0]
    assert coords.shape == (8, 3)


def test_pair_weights_zero_diagonal() -> None:
    pot = _synthetic_potential(5)
    coords = np.random.default_rng(0).normal(scale=4.0, size=(5, 3))
    w = pair_weights(pot, coords)
    np.testing.assert_allclose(np.diag(w), 0.0)
