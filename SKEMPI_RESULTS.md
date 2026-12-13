# SKEMPI ΔΔG test: true mutant potentials do not track experimental ΔΔG_bind

## Question

Does the extracted single-chain potential's mutation response predict
experimental free-energy changes? Earlier tier-3 work used potential
*flattening* as a mutation proxy and found displacement did not
replicate (r = −0.20 vs contact degree) while ΔE did (r = −0.48) —
but flattening is not a real mutation. This test removes that
objection: **true mutant potentials** from per-mutation checkpoint
forwards, scored against experimental ΔΔG_bind from SKEMPI 2.0
(public CSV, no registration; 7,085 mutations).

## Protocol

- Complexes: 1BRS barnase (entity 1, L=110; 47 single mutants) and
  1R0R ovomucoid third domain (entity 2, L=51; 203 single mutants).
- Sampled 20 + 19 mutations spanning the experimental ΔΔG range
  (stride sample over sorted ΔΔG; 1BRS −3.7…+28.5 kJ/mol, 1R0R
  −5.6…+18.7 kJ/mol).
- Per mutation: mutant-sequence forward (large, bf16 trunk), minimize
  mutant potential from the WT minimum; record
  ΔE_fixed = E_mut(x_wt) − E_wt(x_wt), ΔE_relaxed, and displacement
  RMSD(x_mut, x_wt). Experimental ΔΔG_bind = RT·ln(Kd_mut/Kd_wt).
- Harness: `scripts/skempi_ddg_test.py`; raw data: `skempi_results.json`.

## Results (Pearson r / Spearman ρ vs experimental ΔΔG_bind)

| complex | n | ΔE_fixed | ΔE_relaxed | displacement |
|---|---|---|---|---|
| 1BRS barnase | 20 | −0.02 / −0.03 | +0.00 / −0.03 | −0.42 / −0.23 |
| 1R0R ovomucoid | 19 | −0.11 / −0.06 | −0.17 / −0.15 | +0.37 / +0.33 |

No quantity correlates significantly on either complex (all p > 0.05;
1BRS displacement is marginally *negative*, p = 0.06). Stratified by
SKEMPI location class: 1BRS core (COR, n=8) ΔE_fixed r = +0.44 (ns);
1BRS surface/interface (SUP, n=10) r = −0.43 (ns); 1R0R core (n=18)
r = −0.19 (ns). No stratum shows a usable signal.

## Interpretation

The single-chain distogram potential's mutation response does not
track binding ΔΔG, even with true mutant potentials. Two
non-exclusive reasons:

1. **Binding ≠ folding.** ΔΔG_bind includes interface energetics
   (direct partner contacts, desolvation) that a single-chain
   potential cannot represent. SUP mutations on 1BRS — surface
   residues at the barstar interface — are exactly the ones with the
   largest experimental ΔΔG and no single-chain signal.
2. **The potential is a structure-prediction landscape, not a
   thermodynamic one.** Its mutation response reflects how the
   checkpoint re-predicts distances for the mutant sequence, which
   need not order mutations by stability change. Even core mutations
   (COR), which should register as fold destabilization, show no
   consistent ΔE ordering.

This closes the mutation-ΔΔG question negatively at the tested
scale: ESM-Sim mutation response is a mechanics demonstration
(perturbation → minimum shift), not a ΔΔG predictor. A folding-
stability test (ProThermDB ΔΔG_fold) would remove objection (1) but
not (2); ProThermDB's full download sits behind a registration form,
and the tier-3 flattening ΔE replication (r = −0.48 vs contact
degree, a self-consistency quantity) suggests any folding-ΔΔG signal
would be weak. Not pursued.

## Caveats

- n = 39 mutations on 2 complexes; stride-sampled across ΔΔG range.
- ΔE magnitudes are unnormalized log-likelihood sums (hundreds of
  units); only correlation is meaningful.
- Single-chain potentials only; complex-aware potentials (both
  partners in one forward) are a different instrument.
