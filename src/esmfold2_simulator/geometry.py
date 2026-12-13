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


def mean_signed_volume(coords: np.ndarray) -> float:
    """Mean signed volume of consecutive Cα quadruples (i, i+1, i+2, i+3).

    Diagnostic only: on true crystal geometry this is positive for
    L-amino-acid proteins, but on MDS embeddings of posterior-mean
    (expected) distances the global statistic is distorted and can
    anti-correlate with handedness (ubiquitin: crystal +0.10, correct-
    handedness MDS embedding −2.84). Use ``helix_signed_volume`` for the
    handedness decision.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if len(coords) < 4:
        return 0.0
    vols = []
    for i in range(len(coords) - 3):
        m = np.stack(
            [coords[i + 1] - coords[i], coords[i + 2] - coords[i], coords[i + 3] - coords[i]],
            axis=1,
        )
        vols.append(np.linalg.det(m) / 6.0)
    return float(np.mean(vols))


def helix_signed_volume(
    coords: np.ndarray, expected_distances: np.ndarray, thresh: float = 7.0
) -> tuple[float, int]:
    """Mean signed volume over helix-like quadruples only.

    A quadruple (i..i+3) is helix-like when the expected distance
    d(i, i+3) < ``thresh`` Å (α-helix Cα(i)→Cα(i+3) ≈ 5–6 Å). Right-handed
    L-helices give consistently positive volumes (+5.8 to +7.1 Å³ on
    1UBQ/1CRN/1PGB/1HHO/1MBD/1TIM crystals), and — unlike the global mean —
    the statistic survives the posterior-mean distortion of expected
    distances. Returns (mean volume, count); count 0 means no signal.
    """
    coords = np.asarray(coords, dtype=np.float64)
    expected_distances = np.asarray(expected_distances, dtype=np.float64)
    vols = []
    for i in range(len(coords) - 3):
        if expected_distances[i, i + 3] < thresh:
            m = np.stack(
                [coords[i + 1] - coords[i], coords[i + 2] - coords[i], coords[i + 3] - coords[i]],
                axis=1,
            )
            vols.append(np.linalg.det(m) / 6.0)
    if not vols:
        return 0.0, 0
    return float(np.mean(vols)), len(vols)


def fix_handedness(
    coords: np.ndarray, expected_distances: np.ndarray, min_helix: int = 5
) -> tuple[np.ndarray, dict]:
    """Reflect ``coords`` (flip axis 2) if its handedness is non-physical.

    Classical MDS has arbitrary per-axis signs, so the embedding is equally
    likely to be the mirror image; pairwise-distance potentials cannot
    distinguish the two. Reference-free rule: if the helix-restricted mean
    signed volume is negative, flip the third axis. With fewer than
    ``min_helix`` helix-like quadruples there is no reliable signal and the
    coordinates are returned unchanged (callers should then score both
    chiralities). Returns (coords, info) where info records the decision.
    """
    coords = np.asarray(coords, dtype=np.float64)
    out = coords.copy()
    info: dict = {"flipped": False, "helix_msv": 0.0, "n_helix": 0, "applied": False}
    if out.ndim != 2 or out.shape[1] < 3 or len(out) < 4:
        return out, info
    msv, n_helix = helix_signed_volume(out, expected_distances)
    info["helix_msv"] = msv
    info["n_helix"] = n_helix
    if n_helix >= min_helix:
        info["applied"] = True
        if msv < 0:
            out[:, 2] *= -1.0
            info["flipped"] = True
    return out, info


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
