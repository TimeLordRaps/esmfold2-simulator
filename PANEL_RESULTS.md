# Multi-protein panel + extended post-cutoff (2026-12-12)

Five diverse classic folds (crystal references, pre-cutoff) × five
arms (Fast, large-single, large-MSA, Fast+0.5Δ, Fast+1.0Δ), same
protocol as COMBO_RESULTS.md. Raw metrics: `panel_results.json`.
Runner: `scripts/combo_postcutoff.py` (panel ids via ENTRIES).

## Panel results (TM best-chirality / distmat corr vs crystal)

| PDB | fold | L | MSA depth | Fast | large-single | large-MSA | Fast+0.5Δ | Fast+1.0Δ |
|---|---|---|---|---|---|---|---|---|
| 1CRN | crambin α+β | 46 | 12 | 0.146/0.529 | 0.208/0.668 | 0.647/0.979 | 0.645/0.982 | 0.644/0.981 |
| 1PGB | GB1 α/β | 56 | 3 | 0.660/0.987 | 0.686/0.990 | 0.695/0.991 | 0.664/0.988 | 0.676/0.988 |
| 1HHO | hemoglobin α | 141 | 257 | 0.878/0.991 | 0.877/0.990 | 0.878/0.990 | 0.883/0.991 | 0.884/0.991 |
| 1MBD | myoglobin α | 153 | 138 | 0.911/0.992 | 0.910/0.992 | 0.899/0.990 | 0.907/0.991 | 0.900/0.991 |
| 1TIM | TIM barrel α/β | 247 | 257 | 0.898/0.989 | 0.895/0.989 | 0.881/0.986 | 0.891/0.988 | 0.880/0.985 |

Mean TM(best) by arm: Fast 0.699, large-single 0.715, large-MSA 0.800,
Fast+0.5Δ 0.798, Fast+1.0Δ 0.797. Mean RMSDcorr: 3.07 / 2.73 / 1.89 /
1.87 / 1.89 Å.

## Findings

1. **Δ rescues 1CRN — the first clear Δ win.** Crambin single-sequence
   potentials fail (Fast TM 0.146, large-single 0.208); large-MSA
   recovers the fold (0.647) and **Fast+Δ matches it (0.645)** at MSA
   depth only 12. Δ transfer works exactly where the hypothesis says
   it should: when the single-sequence potential is wrong.
2. **Δ is neutral where single-sequence already works** (1PGB, 1HHO,
   1MBD, 1TIM: all arms within ±0.02 TM). Combined with the post-cutoff
   combo test, the Δ effect is target-dependent: decisive on
   1CRN-like failures, negligible on easy targets.
3. **Recovery is topology-dependent, not length-dependent.** 1TIM
   (247aa) and post-cutoff 10BV (248aa) recover (TM 0.88–0.90) while
   10AF/10CW (179aa) and 10AM (231aa) fail in every arm. MDS-init
   basin luck / fold topology dominates over length in this sample
   (n=11 scored across panel + post-cutoff). A multi-start ensemble
   (many inits, select by energy) is the untested lever for the
   failures.
4. **Fast ≈ large** on potential-minimum geometry throughout
   (panel means differ by 0.016 TM, driven by 1CRN).

## Extended post-cutoff (large-single arm, n=6 total at the time)

10AM (231aa): TM 0.115, corr 0.678 — failed. 10BV (248aa): TM 0.878,
corr 0.991 — recovered. 10BT: mmCIF-only (PDB download 404). 10DJ:
unsuitable (chain mismatch). Updated post-cutoff tally: recovered
10BI/10BH (123aa), 10BV (248aa); failed 10AF/10CW (179aa), 10AM
(231aa). See POSTCUTOFF_RESULTS.md (n=4 table there is superseded
for 10AM/10BV by postcutoff_results.json).

> **Superseded:** the post-cutoff set has since expanded to n=30
> entries (26 distinct folds) via mmCIF fallback + residue-mapped
> subset scoring; 10BT and 10DJ now score. See POSTCUTOFF_RESULTS.md.

## Caveats

- Panel proteins are pre-cutoff (memorization cannot be excluded for
  the checkpoint; the post-cutoff set is the contamination-free
  evidence). 1CRN/1PGB/1MBD/1TIM are classic benchmark folds.
- 1SHG/2CI2/1TEN screened unsuitable (entity chain has unresolved
  residues); panel is n=5 of 8 attempted.
- Arm differences ≤0.02 TM are within minimizer noise; the 1CRN Δ
  effect (0.15 → 0.65) is not.
