<div align="center">

<h3>ESMFold2 Simulator: extracting a protein simulator from Biohub's ESMFold2 weights</h3>

<p><strong>Zero-SGD simulator extraction for protein structure:</strong> read a dynamical operator out of a frozen structure-prediction checkpoint, compile it exactly, and simulate perturbations (mutations, ligand binding) as fixed-point responses — extending the foundation-model simulator-extraction approach of <a href="https://github.com/TimeLordRaps/cellgemma-plus">CellSim</a> (building on the broader Program-As-Weights / neural compilation paradigm of RASP, Tracr, and looped programmable transformers).</p>

[![CI](https://github.com/TimeLordRaps/esmfold2-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/TimeLordRaps/esmfold2-simulator/actions/workflows/ci.yml)
[![Paper (PDF)](https://img.shields.io/badge/Paper%20(PDF)-ESM--Sim-2563eb?logo=readthedocs&logoColor=white)](paper/esm_sim.pdf)
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-TimeLordRaps%2Fesm--sim-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/TimeLordRaps/esm-sim)
[![HF Space](https://img.shields.io/badge/Space-ESM--Sim%20v2%20Demo-0ea5e9?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/TimeLordRaps/esm-sim-demo)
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

### ESM-Sim v2: Multi-Target Generality, Multi-Chain Complexes & Trajectory Perturbations

- **Sampler-as-simulator** (`src/esmfold2_simulator/simulator_v2.py`, [`SAMPLER_V2.md`](SAMPLER_V2.md)): extracts the model's own diffusion sampler (`fold()`) alongside raw distogram logits (`extract_distogram_and_sample`) with a measured step-count knee at **12–16 steps** (`DEFAULT_SAMPLING_STEPS = 16`).
- **Multi-chain complex & chain-break energy masking** (`normalize_sequence_input`, `_chain_bond_mask` in `energy.py`, `asym_id`/`entity_id` per chain in `simulator_v2.py`): supports both single-chain `str` and multi-chain `Sequence[str]` complexes without false covalent bonds across chain breaks.
- **Measured v2 General Suite (`scripts/validate_v2_general_suite.py`, RTX 4090 bf16, `v2_general_suite_results.json`):**
  - **Single-chain panel (SDE 16-step vs v1 distogram minimization):** `1UBQ` (`L=76`: SDE TM `0.7916` / `1.93 Å` vs Pot TM `0.6761` / `dCorr 0.9899`), `10FS` (`L=172`, search failure: SDE rescues TM **`0.4383 → 0.8923`**, `1.81 Å`), `10AF` (`L=179`, potential failure: SDE `0.2446` vs Pot `0.2343`, correctly *not* rescued), `10CZ` (`L=151`: `0.8844` vs `0.8898`), `1CRN` (`L=46` single-seq without MSA: SDE `0.1449`, Pot `0.2287`, showing single-seq limits that MSA-$\Delta$ addresses).
  - **Two-chain complex (`1BRS`: Barnase 110aa + Barstar 89aa, contacting biological dimer `C[2:110]–F`, `chain_breaks=[110]`):** `pTM = 0.9667`, `pLDDT = 0.950`; v2 SDE achieves **complex TM = `0.9148`**, **`1.52 Å` RMSD**, **`distmat_corr = 0.9917`**, and **inter-chain Cα `r = 0.9896`** (vs v1 potential-min `TM = 0.3812`, inter-chain `r = 0.7999`).
  - **Matched-seed mutation perturbations (`perturb_trajectory`, `1UBQ`, `seed=0`):** hydrophobic core `I44A` (`Cα RMSD = 0.658 Å`, site shift `0.472 Å`, `ΔpLDDT = -0.0015`, `ΔpTM = -0.0019`) vs surface `K48A` (`Cα RMSD = 0.774 Å`, site shift `0.205 Å`, `ΔpLDDT = +0.0027`, `ΔpTM = +0.0027`).
- **Fail-closed certification** (`src/esmfold2_simulator/certificate.py`, [`CERTIFICATE.md`](CERTIFICATE.md)): wraps minimization and sampler proposals in rigorous lower bounds (LB0 pairwise, LB1 metric LP via HiGHS, LB2 Gram SDP via CLARABEL). Coordinates are returned only when the gap closes (`CERTIFIED`); otherwise output is `INDETERMINATE` with coordinates withheld.
- **Test-time compute & conjoint cross-checks** ([`TTC_SCALING.md`](TTC_SCALING.md), [`CONJOINT_V2.md`](CONJOINT_V2.md)): sampler TTC saturates at the 12–16 step knee; MACE-MP energy coarsely separates native-like ubiquitin Cα from 3 Å decoys (~20 eV gap) as a coarse verifier.
- **Honest generality boundaries:** (a) potential-class single-sequence failures without evolutionary conditioning (`1CRN` single-seq, `10AF`) remain unsolved by the sampler alone; (b) `fold()` / `extract_distogram_and_sample()` still invokes the frozen ESMFold2 trunk for unseen sequences/complexes, whereas pre-extracted potentials run CPU-only; (c) mutation perturbations remain structural/foldability mechanics rather than experimental binding $\Delta\Delta G$ regressors.

## Zero-SGD Simulator Extraction Family

| Domain | Base Model | GitHub Repo | Hugging Face Model | Live Space |
|---|---|---|---|---|
| **Single-Cell GRN (CellSim / CellGemma+)** | `google/cellgemma-e4b` | [`cellgemma-plus`](https://github.com/TimeLordRaps/cellgemma-plus) | [`TimeLordRaps/cellsim`](https://huggingface.co/TimeLordRaps/cellsim) · [`cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus) | [CellGemma+ Studio](https://huggingface.co/spaces/TimeLordRaps/cellgemma-plus) |
| **Protein Structure (ESM-Sim)** | `biohub/ESMFold2.1-Cutoff2025` | [`esmfold2-simulator`](https://github.com/TimeLordRaps/esmfold2-simulator) | [`TimeLordRaps/esm-sim`](https://huggingface.co/TimeLordRaps/esm-sim) | [ESM-Sim v2 Demo](https://huggingface.co/spaces/TimeLordRaps/esm-sim-demo) |
| **Materials (MACE-Materials-Sim)** | `mace_mp` (small) | [`mace-materials-sim`](https://github.com/TimeLordRaps/mace-materials-sim) | [`TimeLordRaps/mace-materials-sim`](https://huggingface.co/TimeLordRaps/mace-materials-sim) | [MACE EOS Explorer](https://huggingface.co/spaces/TimeLordRaps/mace-materials-sim-demo) |
| **Human Connectome (Universal Brain Sim)** | `facebook/universal-brain-*` | [`universal-brain-sim`](https://github.com/TimeLordRaps/universal-brain-sim) | [`TimeLordRaps/universal-brain-sim`](https://huggingface.co/TimeLordRaps/universal-brain-sim) | [3D Connectome Lab](https://huggingface.co/spaces/TimeLordRaps/universal-brain-sim) |

## Relationship to CellSim

[CellSim](https://github.com/TimeLordRaps/cellgemma-plus) extracts a regulatory operator from CellGemma's embeddings and compiles it into an exact simulator (K562 held-out full-profile Pearson +0.599 vs +0.239 mean-shift; target-excluded +0.167 PC1-signed). This project applies the same extraction → compilation → trace-gate → measured-validation pipeline to protein structure, where the "measured data" are experimental structures and mutation-effect assays.

## Quickstart

```bash
pip install -e ".[dev]"        # CPU-only: spec, minimizer, trace gate, controls
python -m pytest tests -q      # 60 tests, ~50 s (single & multi-chain, trace gate, controls, v2)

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
