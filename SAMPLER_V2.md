# ESM-Sim v2: the sampler as simulator

v1 extracted the distogram head as a pairwise potential and minimized it
locally (11/30 post-cutoff folds recovered). The potential is the energy
the checkpoint's own diffusion sampler already knows how to descend —
v1 rediscovered that descent is the hard part. v2 extracts the *sampler*.

## Feasibility (sampler_probe.py, large checkpoint, ubiquitin)

`EsmFold2Model.fold()` runs end-to-end on this machine (bf16, L=76):
output exposes `sample_atom_coords` (1, 608, 3), `plddt`, `pae`, `ptm`,
`distogram_logits`. Full-forward crashes reported in v1 were under GPU
contention; with ~16GB free the path completes.

## v2 design

The diffusion trajectory is the simulation trajectory:

1. **State**: intermediate atom coordinates at each sampling step
   (requires exposing the sampler loop — `num_sampling_steps` is
   configurable; per-step states need a patched loop or hooks).
2. **Perturbation as intervention**: mutation/ligand/partner = modify
   the conditioning (sequence/MSA/features) or inject a bias at an
   intermediate step, then continue denoising. Response = trajectory
   divergence, not just endpoint displacement.
3. **Certificate transfer**: v1's certificate bounds the *potential's*
   global minimum. v2 uses it as a cross-check: sampler endpoint energy
   vs certified bound — agreement certifies the sample; disagreement
   (sampler found lower energy than our minimum, or vice versa) flags
   search failure in whichever method lost. INDETERMINATE when the two
   disagree beyond tolerance.
4. **Ensemble over trajectories**: multiple seeds → distribution over
   endpoints; the v1 K=16 ensemble negative (all starts → same wrong
   basin) becomes a *sampler* ensemble test: does the sampler's global
   search escape potential-defect basins? (It cannot fix a defective
   potential — 10ED's third basin is the potential's global min — but
   it should fix search-class failures like 10FS without hopping.)

## Probe 2 results (sampler_probe2.py, ubiquitin vs 1UBQ)

| Steps | Seed | TMbest | RMSDcorr | Distmat corr | pLDDT | pTM |
|---|---|---|---|---|---|---|
| 10 | 0 | 0.141 | 10.80 | 0.480 | 0.570 | 0.596 |
| 10 | 1 | 0.124 | 11.44 | 0.421 | 0.600 | 0.629 |
| 50 | 0 | 0.785 | 2.11 | 0.952 | 0.901 | 0.905 |

Seed0-vs-seed1 at 10 steps: distmat corr 0.256, max |Δd| 33.5Å — the
short trajectory is unconverged noise. At 50 steps the sampler produces
a real structure (TM 0.785 on this easy target; our potential minimum
reaches corr 0.976 vs crystal — the sampler's edge is on hard targets
where minimization fails, not on ubiquitin). Step count is a load-bearing
hyperparameter: v2 must use ≥50 steps and report seed variance.

## Head-to-head results (sampler_h2h.py, 50 steps, 5 diagnostic targets)

| Target | Class | v1 minimum TM | Sampler TM | Verdict |
|---|---|---|---|---|
| 10FS | search | 0.440 | **0.883** | Sampler rescues (basin hopping: 0.56) |
| 10ED | search→potential | 0.090 | 0.087 | Neither (third basin wins) |
| 10AF | potential | 0.235 | 0.244 | Neither |
| 10CW | potential | 0.290 | 0.306 | Neither |
| 10GJ | marginal | 0.080 | 0.059 | Neither |

The sampler fixes the search class and cannot fix potential defects —
exactly the energy-diagnostic prediction. v2 architecture validated:
sampler for search, potential/certificate analysis for defects,
INDETERMINATE when they disagree.

## Decisive experiments (in order)

1. Sampler vs potential-minimum on the full n=30 post-cutoff set:
   TM recovery (expect ≫11/30), cost per target.
2. Sampler endpoint energy vs v1 certificate gap: agreement certifies,
   disagreement → INDETERMINATE (the cross-check design).
3. Trajectory perturbation: single mutation injected via sequence change
   at step 0 vs re-noising from WT endpoint — displacement correlation
   with the (null) SKEMPI test as the honesty control.
