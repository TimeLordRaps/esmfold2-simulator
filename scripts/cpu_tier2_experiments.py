"""Tier-2 CPU experiments on the saved ubiquitin potential (no GPU).

1. Expansion-bias fixes: chain-weight sweep, excluded-volume repulsion,
   Langevin temperature. Target: Rg within 5% of experimental ~11.5 A
   without collapsing distmat correlation.
2. Bin-calibration sensitivity: affine bin-range variants.
3. Minimizer ablation: MDS vs random vs chain-only init, steps/lr sweep.

Usage:
    python scripts/cpu_tier2_experiments.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from esmfold2_simulator.energy import (
    PairwiseEnergy,
    chain_bond_gradient,
    minimize_fast,
)
from esmfold2_simulator.geometry import (
    classical_mds,
    distance_matrix,
    radius_of_gyration,
    sequential_distances,
)
from esmfold2_simulator.operator import DistogramPotential

ROOT = Path(__file__).resolve().parents[1]
RG_EXPERIMENTAL = 11.5


def load_potential() -> tuple[PairwiseEnergy, np.ndarray]:
    data = np.load(ROOT / "potential_ubiquitin_calibrated.npz")
    bins = data["bins"]
    logits = data["logits"]
    if logits.ndim == 4:
        logits = logits[0]
    return PairwiseEnergy(bins, logits), bins


def expected_distances(energy: PairwiseEnergy) -> np.ndarray:
    return DistogramPotential(energy.bins, energy.logits).expected_distance()


def summarize(coords: np.ndarray, expected: np.ndarray) -> dict:
    d = distance_matrix(coords)
    iu = np.triu_indices(len(coords), k=1)
    seq = sequential_distances(coords)
    return {
        "radius_of_gyration": round(radius_of_gyration(coords), 3),
        "rg_error_pct": round(100.0 * (radius_of_gyration(coords) - RG_EXPERIMENTAL) / RG_EXPERIMENTAL, 2),
        "distmat_corr": round(float(np.corrcoef(d[iu], expected[iu])[0, 1]), 4),
        "seq_dist_mean": round(float(seq.mean()), 3),
        "seq_dist_std": round(float(seq.std()), 3),
    }


def excluded_volume_gradient(coords: np.ndarray, weight: float, dmin: float = 4.0) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(len(coords), k=1)
    grad = np.zeros_like(coords)
    # E = weight * sum_{i<j, |i-j|>1} max(0, dmin - d_ij)^2
    mask = np.zeros_like(d, dtype=bool)
    idx = np.abs(np.arange(len(coords))[:, None] - np.arange(len(coords))[None, :]) > 1
    mask = idx & (d < dmin) & (d > 1e-12)
    coeff = np.where(mask, -2.0 * weight * (dmin - d) / np.maximum(d, 1e-12), 0.0)
    s = np.zeros_like(coeff)
    s[iu] = coeff[iu]
    s = s + s.T
    return np.einsum("ij,ijk->ik", s, diff)


def minimize_custom(energy, coords0, steps=800, lr=0.05, chain_weight=0.0,
                    ev_weight=0.0, temperature=0.0, seed=0):
    rng = np.random.default_rng(seed)
    coords = np.asarray(coords0, dtype=np.float64).copy()
    m = np.zeros_like(coords)
    v = np.zeros_like(coords)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        g = energy.analytic_gradient(coords)
        if chain_weight > 0:
            g = g + chain_bond_gradient(coords, 3.8, chain_weight)
        if ev_weight > 0:
            g = g + excluded_volume_gradient(coords, ev_weight)
        if temperature > 0:
            g = g + rng.normal(0.0, np.sqrt(temperature), size=coords.shape)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1**step)
        v_hat = v / (1 - b2**step)
        coords = coords - lr * m_hat / (np.sqrt(v_hat) + eps)
    return coords


def main() -> None:
    t0 = time.time()
    energy, bins = load_potential()
    expected = expected_distances(energy)
    x_mds = classical_mds(expected)
    results: dict = {"arms": {}}

    print("== 1. Expansion-bias fixes ==", flush=True)
    for cw in (0.0, 1.0, 10.0, 50.0, 200.0):
        coords, _ = minimize_fast(energy, x_mds, steps=800, lr=0.05, chain_weight=cw)
        results["arms"][f"chain_w{cw:g}"] = summarize(coords, expected)
        print(f"chain_w={cw:g}: {results['arms'][f'chain_w{cw:g}']}", flush=True)

    for evw in (1.0, 10.0, 50.0):
        coords = minimize_custom(energy, x_mds, steps=800, lr=0.05, chain_weight=10.0, ev_weight=evw)
        results["arms"][f"chain10_ev{evw:g}"] = summarize(coords, expected)
        print(f"chain10+ev{evw:g}: {results['arms'][f'chain10_ev{evw:g}']}", flush=True)

    for temp in (0.01, 0.1):
        coords = minimize_custom(energy, x_mds, steps=800, lr=0.05, chain_weight=10.0, temperature=temp)
        results["arms"][f"chain10_T{temp:g}"] = summarize(coords, expected)
        print(f"chain10+T{temp:g}: {results['arms'][f'chain10_T{temp:g}']}", flush=True)

    print("== 2. Bin-calibration sensitivity ==", flush=True)
    results["bin_sensitivity"] = {}
    for scale in (0.85, 0.925, 1.0, 1.075, 1.15):
        center = 0.5 * (bins[0] + bins[-1])
        new_bins = center + (bins - center) * scale
        e2 = PairwiseEnergy(new_bins, energy.logits)
        exp2 = expected_distances(e2)
        x0 = classical_mds(exp2)
        coords, _ = minimize_fast(e2, x0, steps=800, lr=0.05, chain_weight=10.0)
        results["bin_sensitivity"][f"scale{scale:g}"] = summarize(coords, exp2)
        print(f"scale={scale:g}: {results['bin_sensitivity'][f'scale{scale:g}']}", flush=True)

    print("== 3. Minimizer ablation ==", flush=True)
    results["minimizer"] = {}
    rng = np.random.default_rng(0)
    inits = {
        "mds": x_mds,
        "random": rng.normal(0, 10.0, size=x_mds.shape),
        "chain_only": np.cumsum(np.tile([3.8, 0.0, 0.0], (len(x_mds), 1)), axis=0),
    }
    for name, x0 in inits.items():
        coords, _ = minimize_fast(energy, x0, steps=800, lr=0.05, chain_weight=10.0)
        results["minimizer"][name] = summarize(coords, expected)
        print(f"init={name}: {results['minimizer'][name]}", flush=True)
    for steps, lr in ((200, 0.05), (800, 0.02), (2000, 0.05)):
        coords, _ = minimize_fast(energy, x_mds, steps=steps, lr=lr, chain_weight=10.0)
        key = f"steps{steps}_lr{lr:g}"
        results["minimizer"][key] = summarize(coords, expected)
        print(f"{key}: {results['minimizer'][key]}", flush=True)

    results["wall_seconds"] = round(time.time() - t0, 1)
    out = ROOT / "validation_tier2_cpu.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out} in {results['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
