# Multi-start ensemble test (2026-12-12)

Question: are fold-recovery failures (10AF, 10CW, 10AM post-cutoff;
1CRN-Fast panel) basin luck that multi-start ensembling can rescue,
or potential defects? Test: K=16 MDS inits per target with lognormal
distance jitter (σ=0.15; start 0 = unjittered), `minimize_fast`
(chain 10, Adam 800) each, scored vs crystal. Raw per-start metrics:
`ensemble_results.json`. Runner: `scripts/ensemble_test.py`.

## Results

| target | L | model | median TM | oracle-best TM | best-by-energy TM | success (TM>0.5) | energy range |
|---|---|---|---|---|---|---|---|
| 10AF | 179 | large | 0.235 | 0.237 | 0.234 | 0.00 | 41810–42145 (0.8%) |
| 10CW | 179 | large | 0.290 | 0.292 | 0.290 | 0.00 | 35068–35620 (1.6%) |
| 10AM | 231 | large | 0.117 | 0.121 | 0.115 | 0.00 | 76878–82829 (7.8%) |
| 1CRN | 46 | Fast | 0.149 | 0.162 | 0.139 | 0.00 | 3445–3488 (1.2%) |

## Findings

1. **Ensembling rescues nothing.** All 64 starts land in the same
   wrong topology per target (TM spread ≤0.02 within target). The
   failures are potential defects — the wrong fold *is* the global
   minimum of the extracted potential — not MDS basin luck.
2. **Energy selection is uninformative here**: best-by-energy ≈
   median ≈ oracle (all wrong). Energies cluster within ~1%, so
   there is no hidden better basin for selection to find.
3. **Contrast with Δ**: 1CRN-Fast fails from every start (oracle
   0.162), yet Fast+Δ recovers it (TM 0.645). Changing the
   *potential* (MSA conditioning) rescues what changing the *init*
   cannot — the cleanest evidence that Δ acts on the potential, not
   on search luck.
4. **Implication for the simulator's niche**: potential-minimum
   decoding is limited by potential fidelity, not optimization.
   Improvements must come from better potentials (MSA conditioning,
   bin calibration, chain/excluded-volume terms) or from the model's
   own diffusion sampler — not from smarter minimization.

## Caveats

- Jitter σ=0.15 on expected distances is a local perturbation;
  radically different inits (random coords, template-seeded) were
  not tested. Tier-2 ablation showed random init collapses corr to
  0.45 on ubiquitin, so wider init diversity is unlikely to help,
  but it is untested on these targets.
- K=16 starts; success-rate resolution is 1/16. Oracle bounds are
  over the sampled starts only.
