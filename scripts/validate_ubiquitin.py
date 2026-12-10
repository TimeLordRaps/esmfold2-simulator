"""End-to-end CPU validation of the ESM-Sim pipeline on ubiquitin (1UBQ).

Loads the extracted distogram potential, runs the full Program-As-Weights
contract with no GPU and no model load:

  1. NumPy spec: classical-MDS init from expected distances, analytic-
     gradient minimization (with and without the chain-bond term).
  2. Torch replay: fail-closed trace gate against the NumPy spec.
  3. Controls: shuffled-residue and random potentials through the same
     pipeline (must collapse toward zero correlation).
  4. Confidence weighting: pLDDT-weighted energy from the saved samples.
  5. Mutation perturbation: residue-profile replacement, displacement
     profile of the re-minimized structure.

Writes a JSON summary to --out (default: validation_ubiquitin.json).

Usage:
    python scripts/validate_ubiquitin.py [--potential PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from esmfold2_simulator.controls import confidence_weights, random_potential, shuffled_potential
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast, mutate_residue_profile, perturb_mutation_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix_correlation, rmsd, sequential_distances, structure_summary
from esmfold2_simulator.operator import DistogramPotential
from esmfold2_simulator.torch_energy import verify_torch_replay

ROOT = Path(__file__).resolve().parents[1]
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def run_pipeline(energy: PairwiseEnergy, expected_ref: np.ndarray, chain_weight: float = 0.0):
    pot = DistogramPotential(energy.bins, energy.logits)
    x0 = classical_mds(pot.expected_distance())
    coords, trace = minimize_fast(energy, x0, steps=800, lr=0.05, chain_weight=chain_weight)
    summary = structure_summary(coords, expected_ref)
    summary["energy_start"] = trace[0]
    summary["energy_end"] = trace[-1]
    summary["steps_run"] = len(trace) - 1
    return coords, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potential", default=str(ROOT / "potential_ubiquitin_calibrated.npz"))
    parser.add_argument("--samples", default=str(ROOT / "potential_ubiquitin.npz"))
    parser.add_argument("--out", default=str(ROOT / "validation_ubiquitin.json"))
    parser.add_argument("--mutation-residue", type=int, default=10)
    args = parser.parse_args()

    t0 = time.time()
    data = np.load(args.potential)
    bins, logits = data["bins"], data["logits"]
    energy = PairwiseEnergy(bins, logits)
    expected = DistogramPotential(bins, logits).expected_distance()
    results: dict = {"sequence": UBIQUITIN, "length": int(logits.shape[0])}

    # 1. Real potential, plain and chain-bonded.
    coords_plain, s_plain = run_pipeline(energy, expected)
    results["real_plain"] = s_plain
    coords_chain, s_chain = run_pipeline(energy, expected, chain_weight=10.0)
    results["real_chain"] = s_chain

    saved = np.load(ROOT / "ubiquitin_mds_minimized.npz")["coords"]
    results["rmsd_vs_saved_mds_minimized"] = rmsd(coords_plain, saved)

    # 2. Torch trace gate (fail-closed).
    rng = np.random.default_rng(3)
    probes = [coords_plain, coords_chain, rng.normal(scale=8.0, size=coords_plain.shape)]
    results["torch_trace_gate"] = verify_torch_replay(energy, probes)

    # 3. Controls through the identical pipeline.
    _, s_shuf = run_pipeline(shuffled_potential(energy, seed=1), expected)
    _, s_rand = run_pipeline(random_potential(energy, seed=1), expected)
    results["control_shuffled"] = s_shuf
    results["control_random"] = s_rand

    # 4. pLDDT confidence weighting from the saved checkpoint samples.
    samples = np.load(args.samples)
    plddt = samples["plddt"].mean(axis=0)
    w_energy = PairwiseEnergy(bins, logits, confidence_weights(plddt))
    _, s_conf = run_pipeline(w_energy, expected)
    results["confidence_weighted"] = s_conf
    results["plddt_mean"] = float(plddt.mean())

    # 5. Mutation perturbation: replace one residue's pair profile with a
    #    shifted-distance profile (preferred distances +4 A), re-minimize.
    r = args.mutation_residue
    shift_bins = np.clip(np.searchsorted(bins, bins + 4.0) - 1, 0, len(bins) - 2)
    shifted = np.take_along_axis(logits[r], shift_bins[None, :], axis=1)[0]
    shifted = np.broadcast_to(shifted, logits[r].shape).copy()
    mut_energy = mutate_residue_profile(energy, r, shifted)
    coords_mut, disp = perturb_mutation_fast(mut_energy, coords_plain, steps=800, lr=0.05)
    results["mutation"] = {
        "residue": r,
        "residue_aa": UBIQUITIN[r],
        "mean_displacement": float(disp.mean()),
        "max_displacement": float(disp.max()),
        "displacement_at_residue": float(disp[r]),
        "distmat_corr_vs_expected": distance_matrix_correlation(coords_mut, expected),
        "seq_distance_mean": float(sequential_distances(coords_mut).mean()),
    }

    results["wall_seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
