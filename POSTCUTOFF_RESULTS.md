# Post-cutoff validation: first results (2026-12-12)

ESM-Sim potential minima (MDS init + analytic-gradient minimization
with chain term) scored against experimental C-alpha traces for PDB
entries released **after 2025-06-30** — uncontaminated for
ESMFold2.1-Cutoff2025. Protocol: large checkpoint, bf16 trunk-only
distogram (num_loops=1, no diffusion sampling; bf16 vs fp32 ubiquitin
distogram corr 0.9998), affine bin calibration, `minimize_fast`
(chain weight 10, Adam, 800 steps). Harness:
`scripts/validate_postcutoff.py`; raw metrics: `postcutoff_results.json`.

## Results (n=4 scored of 30 length-suitable candidates screened)

| PDB | L | TM (direct) | TM (best chirality) | RMSD corr. (Å) | distmat corr | Rg pred/true |
|---|---|---|---|---|---|---|
| 10BI | 123 | 0.717 | 0.717 | 3.35 | 0.976 | 16.08/14.25 (+13%) |
| 10BH | 123 | 0.222 | 0.729 | 3.32 | 0.973 | 15.80/14.13 (+12%) |
| 10AF | 179 | 0.235 | 0.235 | 12.73 | 0.373 | 16.84/14.33 (+18%) |
| 10CW | 179 | 0.140 | 0.290 | 12.77 | 0.516 | 17.83/14.97 (+19%) |

Mean TM (best chirality) 0.49, median 0.50.

## Findings

1. **Length-dependent fold recovery.** At L=123 the potential minimum
   recovers the fold (TM ≈ 0.72, distmat corr ≈ 0.97). At L=179 both
   entries fail (TM ≤ 0.29, corr ≤ 0.52): MDS init + local minimization
   lands in wrong topologies. This is the expected limitation of
   potential-minimum decoding vs diffusion sampling — the sampler
   exists to solve the global search problem that local minimization
   cannot. ESM-Sim's honest niche at this scale is potential
   interrogation (perturbation response), not de novo folding.
2. **Expansion bias replicates post-cutoff** (+12–19% Rg), matching the
   ubiquitin tier-2 finding that the bias lives in the potential's
   expected distances, not the minimizer.
3. **Chirality flips persist** (10BH direct TM 0.222 vs best 0.729):
   MDS handedness is arbitrary; report best-chirality TM/RMSD or fix
   init handedness. Distance-matrix correlation is chirality-blind
   and agrees with the corrected metrics.
4. **Candidate attrition is high**: of 100 sampled post-cutoff ids,
   30 pass length 50–300 for entity 1, and most of those are antibody
   complexes whose entity-1 chain has unresolved residues (CA count ≠
   sequence length) or mmCIF-only entries (`.pdb` download 404).
   Chain-matched fetching + mmCIF fallback would raise yield.

## Caveats

- n=4 scored; 10AM (L=231) was in progress when the batch was stopped
  (GPU contention on the shared machine) and is not included.
- Large checkpoint used (Fast checkpoint not cached locally; disk
  constraint). Both are Cutoff2025, so contamination status is the
  same; Fast-vs-large post-cutoff comparison remains open.
- bf16 trunk numerics verified against fp32 on ubiquitin only
  (corr 0.9998); per-entry bf16 error is assumed comparable.
- TM-scores are computed on C-alpha traces vs crystal C-alpha —
  standard, but not identical to full-atom TM-score conventions.
