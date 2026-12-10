<div align="center">

<h3>ESMFold2 Simulator: extracting a protein simulator from Biohub's ESMFold2 weights</h3>

<p><strong>Program-As-Weights for protein structure:</strong> read a dynamical operator out of a frozen structure-prediction checkpoint, compile it exactly, and simulate perturbations (mutations, ligand binding) as fixed-point responses — the protein analog of <a href="https://github.com/TimeLordRaps/cellgemma-plus">CellSim</a>.</p>

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![Base model](https://img.shields.io/badge/Base%20model-biohub%2FESMFold2.1--Fast--Cutoff2025-2563eb)](https://huggingface.co/biohub/ESMFold2.1-Fast-Cutoff2025)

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

**Specification stage — no results claimed yet.** This repository currently contains:

- The NumPy specification of the energy-landscape simulator (`src/esmfold2_simulator/energy.py`): pairwise energy from distogram logits, gradient minimization to a local minimum, and mutation perturbation as re-minimization under a changed potential. Unit-tested on synthetic potentials.
- The distogram-potential contract (`operator.py`).
- Probe/extraction scripts that load ESMFold2.1-Fast-Cutoff2025, run ubiquitin (PDB 1UBQ), and dump distogram/confidence outputs (`scripts/probe_esmfold2.py`, `scripts/extract_potential.py`).
- The exact-compilation machinery will be reused by design from CellSim (`virtual_cell.py` contract: `ReferenceCell` → compiled block → trace gate); a vendored copy will land with the first compiled operator.

Nothing here has been benchmarked against measured structures. Any future claims will follow the CellSim discipline: controls (shuffled residues, random potentials), paired CIs, and explicit contamination discussion (the Cutoff2025 variant's June 2025 PDB cutoff makes post-cutoff structures a clean held-out test set — a genuine advantage over the CellGemma setting).

## Relationship to CellSim

[CellSim](https://github.com/TimeLordRaps/cellgemma-plus) extracts a regulatory operator from CellGemma's embeddings and compiles it into an exact simulator (K562 held-out full-profile Pearson +0.599 vs +0.239 mean-shift; target-excluded +0.167 PC1-signed). This project applies the same extraction → compilation → trace-gate → measured-validation pipeline to protein structure, where the "measured data" are experimental structures and mutation-effect assays.

## Quickstart (planned)

```bash
pip install -e ".[esm]"
python scripts/probe_esmfold2.py --sequence MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
```

Requires a CUDA GPU for the ESMFold2 forward pass. CPU-only paths (operator math, trace gates) run anywhere.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
