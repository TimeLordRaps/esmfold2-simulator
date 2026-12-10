"""Geometry module tests (CPU, synthetic structures)."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.geometry import (
    classical_mds,
    distance_matrix,
    distance_matrix_correlation,
    kabsch_align,
    radius_of_gyration,
    rmsd,
    sequential_distances,
    structure_summary,
)


def _random_coords(n: int = 12, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=5.0, size=(n, 3))


def test_mds_recovers_distances() -> None:
    coords = _random_coords()
    d = distance_matrix(coords)
    embedded = classical_mds(d)
    np.testing.assert_allclose(distance_matrix(embedded), d, atol=1e-6)


def test_mds_shape_and_centering() -> None:
    coords = _random_coords()
    embedded = classical_mds(distance_matrix(coords))
    assert embedded.shape == coords.shape
    np.testing.assert_allclose(embedded.mean(axis=0), 0.0, atol=1e-10)


def test_kabsch_recovers_rotation() -> None:
    coords = _random_coords()
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    moved = coords @ q.T + np.array([5.0, -3.0, 2.0])
    aligned = kabsch_align(moved, coords)
    assert rmsd(aligned, coords, align=False) < 1e-8


def test_rmsd_zero_for_identical() -> None:
    coords = _random_coords()
    assert rmsd(coords, coords) < 1e-12


def test_radius_of_gyration_translation_invariant() -> None:
    coords = _random_coords()
    assert abs(radius_of_gyration(coords) - radius_of_gyration(coords + 100.0)) < 1e-9


def test_sequential_distances() -> None:
    coords = np.array([[0.0, 0, 0], [3.8, 0, 0], [3.8, 3.8, 0]])
    np.testing.assert_allclose(sequential_distances(coords), [3.8, 3.8])


def test_distmat_corr_self_is_one() -> None:
    coords = _random_coords()
    d = distance_matrix(coords)
    assert abs(distance_matrix_correlation(coords, d) - 1.0) < 1e-12


def test_structure_summary_keys() -> None:
    coords = _random_coords()
    summary = structure_summary(coords, distance_matrix(coords))
    assert set(summary) == {
        "radius_of_gyration",
        "seq_distance_mean",
        "seq_distance_std",
        "distmat_corr_vs_expected",
    }
