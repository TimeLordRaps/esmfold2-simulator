"""Geometry module tests (CPU, synthetic structures)."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.geometry import (
    classical_mds,
    distance_matrix,
    distance_matrix_correlation,
    fix_handedness,
    helix_signed_volume,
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


def _right_handed_helix(n: int = 30) -> np.ndarray:
    """Ideal α-helix Cα trace: radius 2.3 Å, rise 1.5 Å/res, 100°/residue."""
    t = np.deg2rad(100.0) * np.arange(n)
    return np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n)], axis=1)


def test_helix_signed_volume_positive_for_right_handed() -> None:
    helix = _right_handed_helix()
    msv, n_helix = helix_signed_volume(helix, distance_matrix(helix))
    assert n_helix >= 5
    assert msv > 0


def test_fix_handedness_flips_mirror_helix() -> None:
    helix = _right_handed_helix()
    mirrored = helix.copy()
    mirrored[:, 2] *= -1.0
    fixed, info = fix_handedness(mirrored, distance_matrix(helix))
    assert info["applied"] and info["flipped"]
    # distances unchanged by reflection; handedness now matches the original
    np.testing.assert_allclose(distance_matrix(fixed), distance_matrix(helix), atol=1e-9)
    assert rmsd(fixed, helix) < 1e-8


def test_fix_handedness_keeps_correct_helix() -> None:
    helix = _right_handed_helix()
    fixed, info = fix_handedness(helix, distance_matrix(helix))
    assert info["applied"] and not info["flipped"]
    np.testing.assert_allclose(fixed, helix)


def test_fix_handedness_no_signal_without_helix_quadruples() -> None:
    # Extended chain: no i,i+3 pair within 7 Å -> no helix signal -> unchanged.
    extended = np.stack([3.8 * np.arange(20), np.zeros(20), np.zeros(20)], axis=1)
    fixed, info = fix_handedness(extended, distance_matrix(extended))
    assert not info["applied"] and not info["flipped"]
    np.testing.assert_allclose(fixed, extended)


def test_structure_summary_keys() -> None:
    coords = _random_coords()
    summary = structure_summary(coords, distance_matrix(coords))
    assert set(summary) == {
        "radius_of_gyration",
        "seq_distance_mean",
        "seq_distance_std",
        "distmat_corr_vs_expected",
    }
