"""Negative-control tests (CPU, synthetic potentials)."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.controls import confidence_weights, random_potential, shuffled_potential
from esmfold2_simulator.energy import PairwiseEnergy


def _synthetic_potential(length: int = 8, seed: int = 0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 20.0, 18)
    pref = rng.uniform(3.0, 15.0, size=(length, length))
    pref = 0.5 * (pref + pref.T)
    logits = -((bins[None, None, :] - pref[:, :, None]) ** 2) / 4.0
    return PairwiseEnergy(bins, logits)


def test_shuffled_preserves_logit_multiset() -> None:
    pot = _synthetic_potential()
    shuffled = shuffled_potential(pot, seed=1)
    np.testing.assert_allclose(
        np.sort(shuffled.logits.ravel()), np.sort(pot.logits.ravel())
    )


def test_shuffled_changes_assignment() -> None:
    pot = _synthetic_potential()
    shuffled = shuffled_potential(pot, seed=1)
    assert not np.allclose(shuffled.logits, pot.logits)


def test_random_potential_shape_and_scale() -> None:
    pot = _synthetic_potential()
    rand = random_potential(pot, seed=1)
    assert rand.logits.shape == pot.logits.shape
    assert abs(float(rand.logits.std()) - float(pot.logits.std())) < 0.5 * float(pot.logits.std())


def test_confidence_weights_outer_product() -> None:
    w = confidence_weights(np.array([1.0, 0.25]))
    np.testing.assert_allclose(w, [[1.0, 0.5], [0.5, 0.25]])


def test_confidence_weights_rescales_percent() -> None:
    w = confidence_weights(np.array([100.0, 25.0]))
    np.testing.assert_allclose(w, [[1.0, 0.5], [0.5, 0.25]])
