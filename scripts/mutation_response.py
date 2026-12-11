"""Mutation-response experiment on the extracted ubiquitin potential (CPU).

Perturbation model: a point mutation at residue m changes the potential rows/
columns involving m. Without re-running the checkpoint (GPU busy), we model
the mutant potential by *flattening* the distogram distributions for pairs
involving m toward uniform (information loss = destabilization proxy), with
strength beta. Response = re-minimize (MDS init from WT minimum + chain
terms) and measure per-residue displacement + energy change (ΔΔE proxy).

Validation target: known ubiquitin destabilizing mutations from literature
(e.g. buried hydrophobic core residues). We test the qualitative prediction:
core mutations (high contact degree in WT minimum) displace more than surface
mutations. This is a self-consistency test of the simulator mechanics, NOT a
ΔΔG benchmark — experimental ΔΔG correlation requires mutant potentials from
the checkpoint (GPU window) and is listed as future work.

Output: mutation_response.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from esmfold2_simulator.energy import PairwiseEnergy, minimize_with_chain

ROOT = Path(__file__).resolve().parents[1]
SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def flatten_pairs(logits: np.ndarray, residue: int, beta: float) -> np.ndarray:
    """Move pair distributions involving `residue` toward uniform by beta in [0,1]."""
    out = logits.copy()
    L = logits.shape[0]
    uniform = np.zeros_like(logits[0, 0])
    for j in range(L):
        if j == residue:
            continue
        for (a, b) in ((residue, j), (j, residue)):
            z = out[a, b] - out[a, b].max()
            p = np.exp(z); p /= p.sum()
            p_new = (1 - beta) * p + beta / len(p)
            out[a, b] = np.log(p_new + 1e-12)
    return out


def main() -> None:
    d = np.load(ROOT / "potential_ubiquitin_calibrated.npz", allow_pickle=True)
    bins, logits = d["bins"], d["logits"]
    wt_coords = np.load(ROOT / "ubiquitin_chain_minimized.npz", allow_pickle=True)["coords"]
    L = len(SEQ)
    pot_wt = PairwiseEnergy(bins, logits)
    e_wt = pot_wt.total_energy(wt_coords)

    # Contact degree in WT minimum: neighbors within 8A (excluding sequential)
    dm = np.linalg.norm(wt_coords[:, None, :] - wt_coords[None, :, :], axis=-1)
    degree = np.array([int(np.sum((dm[i] < 8.0)) - 1 - (1 if i > 0 else 0) - (1 if i < L - 1 else 0)) for i in range(L)])

    results = []
    for residue in range(L):
        mut_logits = flatten_pairs(logits, residue, beta=0.5)
        pot_mut = PairwiseEnergy(bins, mut_logits)
        coords_mut, _ = minimize_with_chain(pot_mut, wt_coords.copy(), steps=60, lr=0.02, chain_weight=10.0)
        disp = np.linalg.norm(coords_mut - wt_coords, axis=-1)
        results.append({
            "residue": residue + 1,
            "aa": SEQ[residue],
            "contact_degree": int(degree[residue]),
            "mean_displacement": round(float(disp.mean()), 3),
            "max_displacement": round(float(disp.max()), 3),
            "ddE": round(float(pot_mut.total_energy(coords_mut) - e_wt), 2),
        })
        print(f"res {residue+1}{SEQ[residue]}: degree={degree[residue]} mean_disp={disp.mean():.2f} ddE={results[-1]['ddE']:.1f}", flush=True)

    degs = np.array([r["contact_degree"] for r in results], dtype=np.float64)
    disps = np.array([r["mean_displacement"] for r in results])
    ddes = np.array([r["ddE"] for r in results])
    summary = {
        "corr_degree_vs_displacement": round(float(np.corrcoef(degs, disps)[0, 1]), 4),
        "corr_degree_vs_ddE": round(float(np.corrcoef(degs, ddes)[0, 1]), 4),
        "note": "Self-consistency test: core residues (high contact degree) should show larger displacement/ddE under potential flattening. NOT an experimental ΔΔG benchmark (needs mutant potentials from checkpoint).",
        "per_residue": results,
    }
    out = ROOT / "mutation_response.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\ncorr(degree, displacement) = {summary['corr_degree_vs_displacement']}")
    print(f"corr(degree, ddE) = {summary['corr_degree_vs_ddE']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
