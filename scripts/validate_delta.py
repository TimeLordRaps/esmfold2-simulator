"""CPU validation of the MSA-delta correction (no GPU, no model load).

Loads the three potentials from scripts/extract_delta.py and scores, on
the CPU pipeline (MDS init -> analytic-gradient minimization):

  - Fast single-sequence potential (baseline)
  - Large single-sequence potential
  - Large MSA potential (reference the correction must approach)
  - Fast + alpha * delta for alpha in a sweep (the deployment hypothesis)

Scoring is against the large-MSA expected-distance matrix (self-
consistency) and, when --reference-coords is given, against measured
coordinates via distance-matrix correlation and aligned RMSD. The
alpha sweep is the experiment: if Fast+delta(alpha=1) approaches the
large-MSA structure, the Fast model has been made MSA-conditioned in
output space.

Usage:
    python scripts/validate_delta.py --potentials delta_potentials.npz [--reference-coords PDB-derived.npz]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from esmfold2_simulator.delta import apply_delta, gate_alpha, msa_delta
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix_correlation, rmsd, structure_summary
from esmfold2_simulator.operator import DistogramPotential

ROOT = Path(__file__).resolve().parents[1]


def _score(energy: PairwiseEnergy, ref_expected: np.ndarray, ref_coords: np.ndarray | None):
    pot = DistogramPotential(energy.bins, energy.logits)
    x0 = classical_mds(pot.expected_distance())
    coords, _ = minimize_fast(energy, x0, steps=800, lr=0.05)
    summary = structure_summary(coords, ref_expected)
    if ref_coords is not None:
        summary["rmsd_vs_reference"] = rmsd(coords, ref_coords)
        summary["distmat_corr_vs_reference"] = distance_matrix_correlation(
            coords, np.linalg.norm(ref_coords[:, None] - ref_coords[None], axis=-1)
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potentials", default=str(ROOT / "delta_potentials.npz"))
    parser.add_argument("--reference-coords", default=None, help=".npz with a 'coords' (L,3) array")
    parser.add_argument("--msa-depth", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "validation_delta.json"))
    parser.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0")
    args = parser.parse_args()

    t0 = time.time()
    data = np.load(args.potentials)
    bins = data["bins"] if "bins" in data else None
    if bins is None:
        raise SystemExit("potentials file must contain 'bins' (see extract_delta.py)")
    fast = PairwiseEnergy(bins, data["logits_fast"])
    large_single = PairwiseEnergy(bins, data["logits_large_single"])
    large_msa = PairwiseEnergy(bins, data["logits_large_msa"])
    delta = msa_delta(large_msa, large_single)
    ref_expected = DistogramPotential(bins, data["logits_large_msa"]).expected_distance()
    ref_coords = None
    if args.reference_coords:
        ref_coords = np.load(args.reference_coords)["coords"]

    results: dict = {"msa_depth": args.msa_depth, "arms": {}}
    results["arms"]["fast_single"] = _score(fast, ref_expected, ref_coords)
    results["arms"]["large_single"] = _score(large_single, ref_expected, ref_coords)
    results["arms"]["large_msa"] = _score(large_msa, ref_expected, ref_coords)
    for alpha in [float(a) for a in args.alphas.split(",")]:
        corrected = apply_delta(fast, delta, alpha=alpha)
        results["arms"][f"fast_plus_delta_a{alpha:g}"] = _score(corrected, ref_expected, ref_coords)

    if "plddt_fast" in data and args.msa_depth > 0:
        results["gate_alpha_prior"] = gate_alpha(float(np.mean(data["plddt_fast"])), args.msa_depth)

    results["wall_seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
