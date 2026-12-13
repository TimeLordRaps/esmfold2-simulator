# MSA-delta vs crystal reference (independent check, 2026-12-12)

`validation_delta.json` (concurrent session) scores the α-sweep by
self-consistency against the large-MSA expected-distance matrix.
This check re-scores the same arms against the ubiquitin crystal
structure (1UBQ Cα, `ubiquitin_ref.npz`, sequence-verified identical
to the modeled 76-mer) via `scripts/validate_delta.py
--reference-coords`. Full output: `validation_delta_ref.json`.

## Results

| arm | RMSD vs 1UBQ (Å) | RMSD chirality-corrected (Å) | distmat corr vs ref | distmat corr vs expected |
|---|---|---|---|---|
| fast_single | 10.834 | 1.914 | 0.9752 | 0.9554 |
| large_single | 1.885 | 1.885 | 0.9754 | 0.9604 |
| large_msa | 1.831 | 1.831 | 0.9768 | 0.9586 |
| fast+delta α=0.25 | 1.959 | 1.959 | 0.9744 | 0.9571 |
| fast+delta α=0.5 | 10.865 | 2.064 | 0.9726 | 0.9606 |
| fast+delta α=0.75 | 10.838 | 1.963 | 0.9741 | 0.9575 |
| fast+delta α=1.0 | 10.802 | **1.817** | 0.9764 | 0.9556 |

## Findings

1. **Chirality dominates raw RMSD.** MDS initialization from expected
   distances has arbitrary handedness; minimization preserves it.
   Arms with RMSD ≈ 10.8 Å are mirror images (identical distance
   matrices, corr_vs_ref ≈ 0.975). Reflection-corrected RMSD
   (min over direct/reflected) is the meaningful column.
2. **α=1.0 is the right correction strength against crystal.**
   Chirality-corrected RMSD: fast+delta α=1.0 = 1.817 Å, matching
   large_msa (1.831) and beating fast_single (1.914). The
   self-consistency optimum at α=0.5 (corr 0.9606) does not survive
   reference scoring (2.064 Å, worst of the corrected arms) — it was
   metric noise at the 4th decimal. `gate_alpha_prior` (0.35 at
   MSA depth 16) would under-correct.
3. **Distance-matrix correlation vs crystal** (chirality-blind,
   reference-based) agrees: α=1.0 → 0.9764 ≈ large_msa 0.9768 >
   fast_single 0.9752.

## Caveats

- Single protein (ubiquitin, 76 aa), shallow MSA (depth 16).
  RMSD differences ~0.1 Å are within minimizer noise; the α=1.0
  claim rests on agreement of two independent metrics
  (corrected RMSD + corr_vs_ref), not on the 0.014 Å margin alone.
- Chirality correction uses the reference. In deployment, handedness
  must be fixed without one (chiral seed/template, or a
  handedness-aware init) — the distance geometry itself is
  chirality-blind, so this is an initialization issue, not a
  potential issue.
- Reproduction: `validation_delta.json` bit-reproduces on rerun
  (all 8 arms identical); committed test suite 44 passed.
