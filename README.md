<div align="center">

<h3>ESMFold2 Simulator: extracting a protein simulator from Biohub's ESMFold2 weights</h3>

<p><strong>Zero-SGD simulator extraction for protein structure:</strong> read a dynamical operator out of a frozen structure-prediction checkpoint, compile it exactly, and simulate perturbations (mutations, ligand binding) as fixed-point responses — extending the foundation-model simulator-extraction approach of <a href="https://github.com/TimeLordRaps/cellgemma-plus">CellSim</a> (building on the broader Program-As-Weights / neural compilation paradigm of RASP, Tracr, and looped programmable transformers).</p>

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
3. **Perturbation circuits.** Mutation response = fixed-point shift under the extracted potential, compiled into exact blocks (linear + Hill saturation + mass-action-style decay), following the simulator-extraction contract proven in CellSim (inspired by weight-compiled neural execution in RASP / Tracr): NumPy specification first, compilation second, biology third, fail-closed trace gate between every step.

## Status

**Specification validated; experimental accuracy measured and bounded.** The simulator loop (extract → calibrate → embed → minimize → perturb) is validated on ubiquitin and scored against experimental structures on 35 further proteins. Current state:

- **NumPy specification** (`src/esmfold2_simulator/energy.py`): pairwise energy from distogram logits with an exact analytic gradient (verified against central differences to ~1e-9), Adam/GD minimization, harmonic chain-bond term, per-pair confidence weights, and mutation perturbation as re-minimization under a changed potential.
- **Exact torch replay with fail-closed trace gate** (`torch_energy.py`): autograd energies/gradients reproduce the NumPy spec at machine precision (max rel. error ~1e-15 on ubiquitin probes; gate: rel. err < 1e-2, corr > 0.99), mirroring CellSim's `virtual_cell` contract.
- **Geometry + scoring** (`geometry.py`): classical-MDS initialization from expected distances, reference-free chirality correction (`fix_handedness`, helix-restricted signed volume), Kabsch alignment, RMSD, TM-score, distance-matrix correlation, radius of gyration.
- **Negative controls** (`controls.py`): shuffled-residue and random potentials through the identical pipeline (corr 0.03/0.02 vs 0.96 real).
- **MSA-delta correction** (`delta.py`): the large model (`ESMFold2.1-Cutoff2025`) accepts MSA conditioning; the Fast model does not. The within-large-model delta `logits_large_MSA − logits_large_single` isolates the MSA contribution (same architecture/head/binning), and `logits_fast + α·delta` transfers it onto the Fast model's single-sequence potential in output space. `α` is gated by Fast-model uncertainty (pLDDT) and MSA depth. Extraction/validation scripts: `scripts/extract_delta.py` (GPU), `scripts/validate_delta.py` (CPU alpha sweep).
- **Fully local MSA construction** (`scripts/msa_builder.py`): mmseqs2 (native prefilter/align/convertalis) against a local Swiss-Prot DB — no hosted MSA APIs, accounts, or keys. Post-cutoff harness (`scripts/validate_postcutoff.py`) includes mmCIF fallback and residue-mapped subset scoring.

### Measured results

**Ubiquitin (self-consistency + 1UBQ crystal check).** MDS-initialized minimization recovers the expected distance matrix at corr 0.956; against the crystal trace, chirality-corrected RMSD is minimized at α = 1.0 (1.82 Å, matching large-MSA; Fast alone 1.91 Å). Rg is correct at the stated protocol (11.4 vs 11.5 Å); the residual bias is local sequential inflation at low chain weight. The 64-bin distogram edges are not shipped in the checkpoint code (only the confidence head's separate 39 boundaries are); empirical identification gives ≈[1.1, 22.8] Å and shows the choice is immaterial (ΔRg ≤ 0.2 Å) — see `BIN_IDENTIFICATION.md`.

**Post-cutoff benchmark (n=30 entries, 26 distinct folds; uncontaminated).** Potential minima recover folds topology-dependently: 11/30 at TM ≥ 0.5 (successes span L=118–282, corr ≥ 0.86), failures span L=58–234. Length is not the determinant; fold topology is. Expansion bias replicates on recovered entries (+8–20% Rg). The reference-free chirality rule is exact on ubiquitin and 75% accurate (18/24) on new entries. Full table: `POSTCUTOFF_RESULTS.md`.

**Classic-fold panel (n=5).** Where single-sequence potentials already recover the fold, Δ is neutral (all arms within ±0.02 TM). On crambin (1CRN), where Fast and large-single both fail (TM 0.15/0.21), large-MSA recovers (0.65) and **Fast+Δ matches it (0.65)** — the first clear Δ-transfer win, occurring exactly where the hypothesis predicts: when the single-sequence potential is wrong. Panel means: Fast 0.70, large-single 0.72, large-MSA 0.80, Fast+Δ 0.80.

**Hard-target bound.** On nine post-cutoff failures (MSA depths 1–223), large-MSA never rescues large-single (mean ΔTM −0.034) and Fast+Δ does not rescue either (10FS: 0.436 → 0.409). Expected-distance accuracy is identical for single and MSA potentials on these targets — the failures are minimization-level (wrong basin), not potential defects. A UniRef30 rerun (103 GB tarball streamed and filtered on the fly; depths 102–257) confirms the bound is depth-independent (mean ΔTM −0.034 under both MSA sources). Δ rescues wrong potentials, not wrong basins. Multi-start ensembling (K=16) likewise fails on all tested failures (success rate 0.00): wrong topologies are the potentials' global minima.

**Mutation ΔΔG test (negative).** True mutant potentials (per-mutation forwards) on 39 SKEMPI mutations (1BRS, 1R0R) show no correlation with experimental ΔΔG_bind (all |r| ≤ 0.44, ns), overall or by location class. Mutation response is a mechanics demonstration, not a stability predictor. See `SKEMPI_RESULTS.md`.

Claims follow the CellSim discipline: controls (above), explicit contamination discussion (the Cutoff2025 variant's June 2025 PDB cutoff makes post-cutoff structures a clean held-out test set — a genuine advantage over the CellGemma setting), and bounded regimes rather than blanket claims. The paper (`paper/esm_sim.pdf`) carries the full account.

## Relationship to CellSim

[CellSim](https://github.com/TimeLordRaps/cellgemma-plus) extracts a regulatory operator from CellGemma's embeddings and compiles it into an exact simulator (K562 held-out full-profile Pearson +0.599 vs +0.239 mean-shift; target-excluded +0.167 PC1-signed). This project applies the same extraction → compilation → trace-gate → measured-validation pipeline to protein structure, where the "measured data" are experimental structures and mutation-effect assays.

## Quickstart

```bash
pip install -e ".[dev]"        # CPU-only: spec, minimizer, trace gate, controls
python -m pytest tests -q      # 48 tests, ~3 s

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
