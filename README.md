<div align="center">

<h3>ESMFold2 Simulator: extracting a protein simulator from Biohub's ESMFold2 weights</h3>

<p><strong>Program-As-Weights for protein structure:</strong> read a dynamical operator out of a frozen structure-prediction checkpoint, compile it exactly, and simulate perturbations (mutations, ligand binding) as fixed-point responses — the protein analog of <a href="https://github.com/TimeLordRaps/cellgemma-plus">CellSim</a>.</p>

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![Base model](https://img.shields.io/badge/Base%20model-biohub%2FESMFold2.1--Fast--Cutoff2025-2563eb)](https://huggingface.co/biohub/ESMFold2.1-Fast-Cutoff2025)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TimeLordRaps/esmfold2-simulator/blob/main/examples/esmfold2_simulator_colab.ipynb)

</div>

---

> **Disclaimer:** `esmfold2-simulator` is an independent open-source research project. It is not affiliated with, maintained by, or endorsed by Biohub. ESMFold2 is Biohub's model, used here under its released terms. This software is for computational research only.

## Why this exists

Biohub's [ESMFold2.1-Fast-Cutoff2025](https://huggingface.co/biohub/ESMFold2.1-Fast-Cutoff2025) predicts all-atom 3D structures directly from sequence (single-sequence, inference-optimized, PDB cutoff June 30, 2025). Like CellGemma, it is normally used as a one-shot predictor: sequence in, structure out.

This project asks the CellSim question of ESMFold2: **does the frozen checkpoint already contain a usable dynamical operator — an energy landscape over conformations — that can be extracted and executed as a simulator, rather than re-run as a black-box predictor?**

Candidate extracted objects, in order of increasing ambition:

1. **Contact/distogram operator.** The model's distogram head defines a pairwise potential over residues. Treating it as an energy function $E(x)$ over coordinates $x$, perturbations (point mutations, ligand placement) become changes to $E$, and the predicted structure is its minimum. Simulating = minimizing, exactly, with a trace gate against a NumPy specification.
2. **Confidence landscape.** pLDDT/pTM heads define a scalar field over sequence/structure space; its gradients define a "foldability" dynamics.
3. **Perturbation circuits.** Mutation response = fixed-point shift under the extracted potential, compiled into exact blocks (linear + Hill saturation + mass-action-style decay), following the Program-As-Weights contract proven in CellSim: NumPy specification first, compilation second, biology third, fail-closed trace gate between every step.

## Status

**Ubiquitin validated end-to-end on CPU; MSA-delta correction implemented, awaiting a GPU window.** Current state:

- **NumPy specification** (`src/esmfold2_simulator/energy.py`): pairwise energy from distogram logits with an exact analytic gradient (verified against central differences to ~1e-9), Adam/GD minimization, harmonic chain-bond term, per-pair confidence weights, and mutation perturbation as re-minimization under a changed potential.
- **Exact torch replay with fail-closed trace gate** (`torch_energy.py`): autograd energies/gradients reproduce the NumPy spec at machine precision (max rel. error ~1e-15 on ubiquitin probes; gate: rel. err < 1e-2, corr > 0.99), mirroring CellSim's `virtual_cell` contract.
- **Geometry + scoring** (`geometry.py`): classical-MDS initialization from expected distances, Kabsch alignment, RMSD, distance-matrix correlation, radius of gyration.
- **Negative controls** (`controls.py`): shuffled-residue and random potentials through the identical pipeline.
- **MSA-delta correction** (`delta.py`): the large model (`ESMFold2.1-Cutoff2025`) accepts MSA conditioning; the Fast model does not. The within-large-model delta `logits_large_MSA − logits_large_single` isolates the MSA contribution (same architecture/head/binning), and `logits_fast + α·delta` transfers it onto the Fast model's single-sequence potential in output space. `α` is gated by Fast-model uncertainty (pLDDT) and MSA depth. Extraction/validation scripts: `scripts/extract_delta.py` (GPU), `scripts/validate_delta.py` (CPU alpha sweep).

### Ubiquitin results (CPU, `scripts/validate_ubiquitin.py`, ~20 s)

| Arm | Distmat corr vs expected | $R_g$ (Å) | Seq-dist mean (Å) |
|---|---|---|---|
| Real potential, MDS + minimize | **0.960** | 13.84 | 6.31 |
| Real + chain-bond term | 0.940 | 13.73 | 4.28 |
| pLDDT-confidence-weighted | 0.957 | 13.91 | 6.25 |
| Control: shuffled residues | 0.033 | 13.84 | 17.49 |
| Control: random potential | 0.022 | 7.78 | 10.24 |

The minimized structure lands 0.93 Å RMSD from the previously saved MDS-minimized coordinates. A synthetic residue-profile mutation displaces the mutated residue most (0.43 Å vs 0.11 Å mean) — a localized response, as expected. Full numbers in `validation_ubiquitin.json`.

Not yet benchmarked against measured structures beyond ubiquitin self-consistency. Future claims will follow the CellSim discipline: controls (above), paired CIs, and explicit contamination discussion (the Cutoff2025 variant's June 2025 PDB cutoff makes post-cutoff structures a clean held-out test set — a genuine advantage over the CellGemma setting). The MSA-delta alpha sweep on held-out post-cutoff targets is the next experiment.

## Relationship to CellSim

[CellSim](https://github.com/TimeLordRaps/cellgemma-plus) extracts a regulatory operator from CellGemma's embeddings and compiles it into an exact simulator (K562 held-out full-profile Pearson +0.599 vs +0.239 mean-shift; target-excluded +0.167 PC1-signed). This project applies the same extraction → compilation → trace-gate → measured-validation pipeline to protein structure, where the "measured data" are experimental structures and mutation-effect assays.

## Quickstart

```bash
pip install -e ".[dev]"        # CPU-only: spec, minimizer, trace gate, controls
python -m pytest tests -q      # 41 tests, ~2 s

python scripts/validate_ubiquitin.py   # full CPU pipeline on the saved ubiquitin potential (~20 s)

pip install -e ".[esm]"        # GPU extraction (requires CUDA)
python scripts/probe_esmfold2.py --sequence MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
python scripts/extract_delta.py --sequence SEQ --msa PATH.a3m --out delta_potentials.npz
python scripts/validate_delta.py --potentials delta_potentials.npz --msa-depth N
```

Requires a CUDA GPU for the ESMFold2 forward passes. CPU-only paths (operator math, trace gates, validation) run anywhere.

**Colab:** [`examples/esmfold2_simulator_colab.ipynb`](examples/esmfold2_simulator_colab.ipynb) runs the full pipeline on a GPU runtime (A100/H100 recommended for the large model + MSA): extraction of the Fast/large-single/large-MSA potentials, fail-closed trace gate, CPU scoring of every delta arm (α sweep), controls, and a downloadable results JSON. Set `SEQUENCE`/`MSA_PATH` in section 1; pick a hard target (low Fast pLDDT, deep MSA) for the decisive delta run.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
