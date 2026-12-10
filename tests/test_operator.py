"""DistogramPotential contract tests (CPU, no model load)."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.operator import DistogramPotential


def test_expected_distance_uniform_logits() -> None:
    bins = np.array([2.0, 4.0, 6.0, 8.0])
    logits = np.zeros((3, 3, 4))
    pot = DistogramPotential(bins, logits)
    expected = pot.expected_distance()
    assert expected.shape == (3, 3)
    np.testing.assert_allclose(expected, 5.0)


def test_expected_distance_peaked_logits() -> None:
    bins = np.array([2.0, 4.0, 6.0, 8.0])
    logits = np.full((2, 2, 4), -20.0)
    logits[:, :, 1] = 20.0
    pot = DistogramPotential(bins, logits)
    np.testing.assert_allclose(pot.expected_distance(), 4.0, atol=1e-6)


def test_shape_validation() -> None:
    try:
        DistogramPotential(np.array([1.0, 2.0]), np.zeros((3, 4, 2)))
    except ValueError:
        return
    raise AssertionError("expected shape validation failure")
