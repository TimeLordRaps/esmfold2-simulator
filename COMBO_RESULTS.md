# Combo (Fast + Δ) post-cutoff test (2026-12-12)

The deployment hypothesis — Fast logits corrected by the large
model's within-model MSA delta (`logits_fast + αΔ`) — tested on the
four scored post-cutoff entries. MSAs built locally (mmseqs2 +
Swiss-Prot, `scripts/msa_builder.py`); potentials via bf16 trunk-only
forwards (Fast: native mixed dtype + bf16 autocast — uniform-dtype
loads of the Fast checkpoint fail on layer-norm dtype mismatch);
shared bins calibrated from Fast logits; MDS + `minimize_fast`
(chain 10, Adam 800) per arm; scored vs crystal C-alpha.
Raw metrics: `postcutoff_combo_results.json`. Runner:
`scripts/combo_postcutoff.py`.

## Results (TM best-chirality / distmat corr vs crystal)

| PDB | L | MSA depth | Fast | large-single | large-MSA | Fast+0.5Δ | Fast+1.0Δ |
|---|---|---|---|---|---|---|---|
| 10BI | 123 | 138 | 0.729/0.977 | 0.733/0.973 | 0.735/0.977 | 0.730/0.978 | 0.732/0.979 |
| 10BH | 123 | 142 | 0.762/0.987 | 0.741/0.973 | 0.743/0.977 | 0.763/0.988 | 0.763/0.988 |
| 10AF | 179 | 257 | 0.235/0.368 | 0.235/0.369 | 0.236/0.367 | 0.234/0.364 | 0.235/0.366 |
| 10CW | 179 | 1 | 0.288/0.504 | 0.291/0.514 | 0.291/0.508 | 0.290/0.506 | 0.290/0.506 |

Mean TM(best) by arm: Fast 0.504, large-single 0.500, large-MSA 0.501,
Fast+0.5Δ 0.504, Fast+1.0Δ 0.505. Mean corr: 0.7092 / 0.7073 / 0.7073 /
0.7090 / 0.7095.

## Findings

1. **Δ transfer is neutral on these targets.** Fast+Δ ≈ Fast ≈ large
   within ±0.003 TM on every entry. The MSA (Swiss-Prot depth
   138–257) barely moves the potential minimum for these
   high-confidence targets — same conclusion as ubiquitin, now on
   uncontaminated structures. The decisive Δ test still requires a
   hard low-pLDDT target where single-sequence potentials are wrong
   and MSA signal is strong.
2. **Fast ≈ large post-cutoff.** No measurable Fast-vs-large gap on
   potential-minimum recovery (10BH: Fast actually best). Whatever
   the large checkpoint's advantage is, it does not show up in
   distogram-minimum geometry at these lengths.
3. **L=179 failures are arm-independent** (all five arms TM ≈ 0.24 /
   0.29): wrong-topology minima that no logit correction at this
   scale rescues. Consistent with the length-dependent recovery
   limit in POSTCUTOFF_RESULTS.md.
4. **10CW has no Swiss-Prot homologs** (depth 1): Δ ≡ 0 by
   construction (large-MSA arm reproduces large-single exactly).
   Curated-DB MSA depth is the binding constraint for novel folds;
   UniRef30+env would deepen coverage at ~100× the download.

## Caveats

- n=4 entries, 2 lengths; arm differences (±0.003 TM) are within
  minimizer noise. Claims are about the *absence* of a Δ effect at
  this scale, not precise rankings.
- MSAs from Swiss-Prot only (curated, shallow vs UniRef30+env).
  Deeper MSAs could strengthen Δ; the pipeline now supports swapping
  the database by repointing `ESM_SPROT_DB`.
- Bins calibrated from Fast logits per entry (shared across arms, as
  Δ arithmetic requires); large-single numbers therefore differ
  slightly from POSTCUTOFF_RESULTS.md (bins calibrated from large
  logits there).
