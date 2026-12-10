"""Geometry utilities: MDS initialization, alignment, and structure metrics.

The distogram potential defines preferred distances, not coordinates.
Classical MDS turns an expected-distance matrix into a 3D embedding that
serves as the minimization starting point (the pipeline that produced the
saved ubiquitin coordinates). Metrics here are the scoring side of the
Program-As-Weights contract: distance-matrix correlation against the
potential's own expected distances, radius of gyration, sequential
Cα–Cα spacing, and Kabsch-aligned RMSD between two structures.
"""

from __future__ import annotations

import numpy as np


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


def classical_mds(distances: np.ndarray, ndim: int = 3) -> np.ndarray:
    """Embed a distance matrix in ``ndim`` dimensions by classical MDS.

    Double-centers the squared-distance matrix and takes the top
    ``ndim`` eigenpairs. Eigenvalues are clipped at zero (non-Euclidean
    inputs from a posterior-mean distance matrix are expected).
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError("distances must be a square matrix")
    n = d.shape[0]
    d2 = d**2
    row_mean = d2.mean(axis=1, keepdims=True)
    col_mean = d2.mean(axis=0, keepdims=True)
    grand = d2.mean()
    b = -0.5 * (d2 - row_mean - col_mean + grand)
    eigvals, eigvecs = np.linalg.eigh(b)
    order = np.argsort(eigvals)[::-1][:ndim]
    vals = np.clip(eigvals[order], 0.0, None)
    coords = eigvecs[:, order] * np.sqrt(vals)[None, :]
    return coords - coords.mean(axis=0, keepdims=True)


def kabsch_align(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate/translate ``mobile`` onto ``reference`` (both (L, 3))."""
    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mobile.shape != reference.shape:
        raise ValueError("mobile and reference must have the same shape")
    mob_c = mobile - mobile.mean(axis=0, keepdims=True)
    ref_c = reference - reference.mean(axis=0, keepdims=True)
    h = mob_c.T @ ref_c
    u, _, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1
        rot = vt.T @ u.T
    return mob_c @ rot.T + reference.mean(axis=0, keepdims=True)


def rmsd(a: np.ndarray, b: np.ndarray, align: bool = True) -> float:
    """Root-mean-square deviation between two (L, 3) structures."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if align:
        a = kabsch_align(a, b)
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def radius_of_gyration(coords: np.ndarray) -> float:
    coords = np.asarray(coords, dtype=np.float64)
    centered = coords - coords.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(centered**2, axis=-1))))


def sequential_distances(coords: np.ndarray) -> np.ndarray:
    """Cα–Cα distances between consecutive residues, shape (L-1,)."""
    coords = np.asarray(coords, dtype=np.float64)
    return np.linalg.norm(coords[1:] - coords[:-1], axis=-1)


def distance_matrix_correlation(coords: np.ndarray, expected: np.ndarray) -> float:
    """Pearson correlation between structure and expected distance matrices.

    Uses the strict upper triangle (i < j), the same coordinates the
    energy sums over.
    """
    d = distance_matrix(coords)
    expected = np.asarray(expected, dtype=np.float64)
    if d.shape != expected.shape:
        raise ValueError("expected must match the structure distance matrix shape")
    iu = np.triu_indices(d.shape[0], k=1)
    return float(np.corrcoef(d[iu], expected[iu])[0, 1])


def structure_summary(coords: np.ndarray, expected: np.ndarray | None = None) -> dict:
    """One-call metric bundle for a candidate structure."""
    seq = sequential_distances(coords)
    summary = {
        "radius_of_gyration": radius_of_gyration(coords),
        "seq_distance_mean": float(seq.mean()) if seq.size else 0.0,
        "seq_distance_std": float(seq.std()) if seq.size else 0.0,
    }
    if expected is not None:
        summary["distmat_corr_vs_expected"] = distance_matrix_correlation(coords, expected)
    return summary
