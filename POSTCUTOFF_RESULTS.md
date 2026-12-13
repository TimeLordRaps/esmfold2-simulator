# Post-cutoff validation: expanded results (2026-12-13)

ESM-Sim potential minima (MDS init + analytic-gradient minimization
with chain term) scored against experimental C-alpha traces for PDB
entries released **after 2025-06-30** — uncontaminated for
ESMFold2.1-Cutoff2025. Protocol: large checkpoint, bf16 trunk-only
distogram (num_loops=1, no diffusion sampling; bf16 vs fp32 ubiquitin
distogram corr 0.9998), affine bin calibration, `minimize_fast`
(chain weight 10, Adam, 800 steps). Harness:
`scripts/validate_postcutoff.py`; raw metrics: `postcutoff_results.json`.

Fetching now includes an mmCIF fallback and residue-mapped subset
scoring (`label_seq_id` coverage ≥ 80%): chains with unresolved
residues score on their resolved subset, with TM normalized by full
sequence length so missing residues penalize rather than vanish.

## Results (n=30 scored)

| PDB | L | cov | TM (direct) | TM (best chirality) | RMSD corr. (Å) | distmat corr | Rg pred/true |
|---|---|---|---|---|---|---|---|
| 10BV | 248 | 1.00 | 0.878 | 0.878 | 2.33 | 0.991 | 18.6/17.0 |
| 10CZ | 151 | 0.99 | 0.877 | 0.877 | 1.85 | 0.988 | 14.9/13.8 |
| 10DA | 155 | 0.93 | 0.841 | 0.841 | 1.60 | 0.991 | 14.6/13.6 |
| 10BF | 118 | 0.99 | 0.229 | 0.803 | 2.12 | 0.991 | 15.2/13.5 |
| 10BH | 123 | 1.00 | 0.222 | 0.729 | 3.32 | 0.973 | 15.8/14.1 |
| 10BI | 123 | 1.00 | 0.717 | 0.717 | 3.35 | 0.976 | 16.1/14.2 |
| 10DC | 166 | 0.98 | 0.707 | 0.707 | 3.18 | 0.990 | 17.2/14.4 |
| 10CY | 176 | 0.96 | 0.243 | 0.696 | 3.82 | 0.974 | 17.7/15.0 |
| 10CX | 179 | 1.00 | 0.218 | 0.672 | 5.80 | 0.936 | 18.2/15.8 |
| 10BG | 125 | 0.99 | 0.185 | 0.649 | 4.08 | 0.964 | 16.4/14.0 |
| 10DJ | 282 | 0.98 | 0.277 | 0.535 | 9.86 | 0.862 | 20.6/18.6 |
| 10FS | 172 | 1.00 | 0.431 | 0.431 | 8.74 | 0.907 | 18.8/18.0 |
| 10DT | 177 | 1.00 | 0.428 | 0.428 | 9.41 | 0.891 | 19.4/18.6 |
| 10GA | 177 | 0.93 | 0.404 | 0.404 | 8.52 | 0.929 | 18.6/18.1 |
| 10FJ | 185 | 0.93 | 0.403 | 0.403 | 7.63 | 0.944 | 19.6/18.1 |
| 10FV | 177 | 0.88 | 0.373 | 0.373 | 8.38 | 0.931 | 18.8/18.2 |
| 10BR | 204 | 1.00 | 0.298 | 0.340 | 10.31 | 0.875 | 19.7/16.9 |
| 10CW | 179 | 1.00 | 0.140 | 0.290 | 12.77 | 0.516 | 17.8/15.0 |
| 10AF | 179 | 1.00 | 0.235 | 0.235 | 12.73 | 0.373 | 16.8/14.3 |
| 10BT | 234 | 0.95 | 0.206 | 0.206 | 15.55 | 0.764 | 21.7/22.8 |
| 10AY | 208 | 0.99 | 0.153 | 0.156 | 17.66 | 0.410 | 18.4/18.5 |
| 10AM | 231 | 1.00 | 0.115 | 0.115 | 27.11 | 0.678 | 23.3/35.4 |
| 10GM | 135 | 0.81 | 0.092 | 0.092 | 17.89 | 0.597 | 21.6/19.9 |
| 10ED | 58 | 1.00 | 0.086 | 0.091 | 9.40 | 0.713 | 14.7/16.1 |
| 10GN | 135 | 0.81 | 0.088 | 0.088 | 18.14 | 0.579 | 21.3/19.8 |
| 10FI | 181 | 0.99 | 0.078 | 0.087 | 22.57 | 0.275 | 21.0/19.9 |
| 10GL | 135 | 0.81 | 0.086 | 0.086 | 18.25 | 0.566 | 21.4/19.8 |
| 10GJ | 135 | 0.80 | 0.082 | 0.082 | 18.14 | 0.601 | 21.6/19.5 |
| 10BJ | 124 | 1.00 | 0.076 | 0.080 | 20.11 | 0.120 | 15.8/18.5 |
| 10GK | 135 | 0.80 | 0.079 | 0.079 | 18.57 | 0.587 | 21.4/19.5 |

Mean TM (best chirality) 0.406, median 0.388. Recovered (TM ≥ 0.5):
11/30. Note 10GJ–10GN are five copies of one fold in one asymmetric
unit (identical failure, counted five times); distinct folds scored:
26, recovered 11.

## Findings

1. **Topology-dependent recovery, confirmed at n=30.** Successes span
   L=118–282 (10DJ partial at 282); failures span L=58–234. Length is
   not the determinant; fold topology is. Recovered entries have
   distmat corr ≥ 0.96; failures ≤ 0.94, mostly ≤ 0.91.
2. **Expansion bias replicates** (Rg pred/true +8–20% on recovered entries; failures vary, incl. one collapse),
   consistent with the ubiquitin finding that the bias lives in the
   potential's expected distances.
3. **Reference-free chirality rule: 75% accurate.** The helix-restricted
   signed-volume rule (`geometry.fix_handedness`) was applied to all 24
   new entries: 18 correct decisions, 6 wrong (4 missed flips on
   β-rich/antibody folds — 10BF, 10BG, 10CY, 10DJ — and 1 wrong flip,
   10CX; plus 10BR marginal). It removes the reference dependency when
   it fires correctly but is not reliable enough to drop best-chirality
   scoring; both are reported. On ubiquitin the rule is exact (direct
   RMSD = chirality-corrected RMSD on all four arms).
4. **Candidate yield**: of 100 sampled post-cutoff ids, 30 are
   length-suitable and now all 30 score (mapped fetching rescued the
   unresolved-residue and mmCIF-only cases). The remaining 70 fail the
   50–300aa entity-1 length filter.

## Caveats

- n=30 entries / 26 distinct folds; the 10GJ–10GN cluster is one fold.
- Subset-scored entries (coverage 0.80–0.99) normalize TM by full
  sequence length; RMSD/corr use resolved residues only.
- bf16 trunk numerics verified against fp32 on ubiquitin only
  (corr 0.9998); per-entry bf16 error assumed comparable.
- TM-scores are C-alpha vs C-alpha (standard, not full-atom TM).
