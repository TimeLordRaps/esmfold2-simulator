"""Tier-3 CPU experiments on saved potentials (no GPU).

1. Full flattening mutation scan on ubiquitin: per-residue displacement
   and dE vs wild-type contact degree (replicates +0.38 / -0.43).
2. Ligand perturbation: synthetic ligand placed near a surface pocket,
   re-minimize with an added attractive term, measure pocket displacement.
3. Second-protein check: probe_local.npz identity/length audit.

Usage:
    python scripts/cpu_tier3_experiments.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix
from esmfold2_simulator.operator import DistogramPotential

ROOT = Path(__file__).resolve().parents[1]


def load_calibrated() -> PairwiseEnergy:
    data = np.load(ROOT / "potential_ubiquitin_calibrated.npz")
    logits = data["logits"]
    if logits.ndim == 4:
        logits = logits[0]
    return PairwiseEnergy(data["bins"], logits)


def flatten_residue(energy: PairwiseEnergy, residue: int, beta: float = 0.5) -> PairwiseEnergy:
    logits = energy.logits.copy()
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    uniform = np.full_like(p, 1.0 / p.shape[-1])
    p_flat = (1 - beta) * p + beta * uniform
    flat_logits = np.log(np.maximum(p_flat, 1e-12))
    logits[residue, :, :] = flat_logits[residue, :, :]
    logits[:, residue, :] = flat_logits[:, residue, :]
    return PairwiseEnergy(energy.bins, logits, energy.weights)


def main() -> None:
    t0 = time.time()
    energy = load_calibrated()
    L = energy.length
    expected = DistogramPotential(energy.bins, energy.logits).expected_distance()
    x0 = classical_mds(expected)
    x_wt, _ = minimize_fast(energy, x0, steps=800, lr=0.05, chain_weight=10.0)
    e_wt = energy.total_energy(x_wt)

    d_wt = distance_matrix(x_wt)
    contact_degree = (d_wt < 8.0).sum(axis=1) - 1

    print(f"WT minimized: E={e_wt:.1f}, L={L}", flush=True)
    displacements = []
    dEs = []
    for m in range(L):
        e_mut = flatten_residue(energy, m, beta=0.5)
        x_mut, _ = minimize_fast(e_mut, x_wt, steps=300, lr=0.05, chain_weight=10.0)
        disp = float(np.linalg.norm(x_mut[m] - x_wt[m]))
        mean_disp = float(np.linalg.norm(x_mut - x_wt, axis=-1).mean())
        dE = float(e_mut.total_energy(x_mut) - e_wt)
        displacements.append((disp, mean_disp))
        dEs.append(dE)
        if (m + 1) % 19 == 0:
            print(f"  scan {m+1}/{L}", flush=True)

    disp_at = np.array([d[0] for d in displacements])
    mean_disp = np.array([d[1] for d in displacements])
    dEs = np.array(dEs)
    r_disp_contact = float(np.corrcoef(disp_at, contact_degree)[0, 1])
    r_mean_contact = float(np.corrcoef(mean_disp, contact_degree)[0, 1])
    r_dE_contact = float(np.corrcoef(dEs, contact_degree)[0, 1])

    print(f"disp@residue vs contact degree: r={r_disp_contact:+.3f}", flush=True)
    print(f"mean disp vs contact degree:    r={r_mean_contact:+.3f}", flush=True)
    print(f"dE vs contact degree:           r={r_dE_contact:+.3f}", flush=True)

    # Ligand perturbation: attractive harmonic term to a fixed point near residue 10
    ligand_pos = x_wt[10] + np.array([5.0, 0.0, 0.0])
    pocket = [i for i in range(L) if np.linalg.norm(x_wt[i] - ligand_pos) < 10.0]
    print(f"ligand pocket residues: {pocket}", flush=True)

    def ligand_minimize(weight: float):
        coords = x_wt.copy()
        m_ = np.zeros_like(coords)
        v_ = np.zeros_like(coords)
        b1, b2, eps = 0.9, 0.999, 1e-8
        from esmfold2_simulator.energy import chain_bond_gradient
        for step in range(1, 501):
            g = energy.analytic_gradient(coords) + chain_bond_gradient(coords, 3.8, 10.0)
            for i in pocket:
                g[i] += 2.0 * weight * (coords[i] - ligand_pos)
            m_ = b1 * m_ + (1 - b1) * g
            v_ = b2 * v_ + (1 - b2) * g * g
            coords = coords - 0.05 * (m_ / (1 - b1**step)) / (np.sqrt(v_ / (1 - b2**step)) + eps)
        return coords

    lig_results = {}
    for w in (0.1, 1.0):
        x_lig = ligand_minimize(w)
        disp_all = np.linalg.norm(x_lig - x_wt, axis=-1)
        lig_results[f"w{w:g}"] = {
            "pocket_mean_disp": round(float(disp_all[pocket].mean()), 3),
            "global_mean_disp": round(float(disp_all.mean()), 3),
            "pocket_max_disp": round(float(disp_all[pocket].max()), 3),
        }
        print(f"ligand w={w:g}: {lig_results[f'w{w:g}']}", flush=True)

    # Second-protein audit: probe_local.npz
    probe = np.load(ROOT / "probe_local.npz")
    probe_info = {k: (probe[k].shape if hasattr(probe[k], "shape") else type(probe[k]).__name__) for k in probe.files}
    print(f"probe_local keys/shapes: {probe_info}", flush=True)

    results = {
        "mutation_scan": {
            "r_disp_at_residue_vs_contact": round(r_disp_contact, 3),
            "r_mean_disp_vs_contact": round(r_mean_contact, 3),
            "r_dE_vs_contact": round(r_dE_contact, 3),
            "mean_disp_at_residue": round(float(disp_at.mean()), 3),
            "mean_global_disp": round(float(mean_disp.mean()), 3),
        },
        "ligand": lig_results,
        "probe_local": {k: str(v) for k, v in probe_info.items()},
        "wall_seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "validation_tier3_cpu.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out} in {results['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
