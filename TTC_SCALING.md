# Test-time compute scaling: simulator+TTC vs base model (equal wall time)

Framing (J-space): recent interpretability work (Jacobian lens,
arXiv:2607.15495) identifies a "J-space" — representations poised for
verbal report, where intermediate reasoning happens. Our Jacobian
operator result is the simulator analog: reading the model's *response
structure* (what it is poised to output under perturbation) beats
reading static geometry. TTC question: our simulators run 10²–10³×
faster than the base models; at equal wall time, does spending the
budget on simulator-side compute close the accuracy gap?

## CellSim (CPU simulator vs GPU generative model)

- Simulator: 37–41 ms/knockdown. Base model (Pillar I @8192): ~1–2 min/knockdown.
- **Operator ensemble TTC** (24 variants, mean/median/trimmed):
  target-excluded +0.154/+0.136/+0.141 vs single shipped +0.156 —
  **no gain** (full-profile +0.598 vs +0.569). Ensembling variants of
  one operator is information-limited, not compute-limited.
- **Jacobian probes TTC**: operator from Pillar response Jacobian
  +0.235 target-excluded (vs +0.156 embedding). Test-time compute pays
  when spent *probing the base model* (each probe ~1–2 min buys a
  Jacobian column reused at 37 ms/query thereafter), not when spent
  re-solving the same operator.

## ESM-Sim (sampler TTC on 10FS, the search-failure target)

| Steps | TM (seed0/1) | Wall |
|---|---|---|
| 10 | 0.275 / 0.267 | ~5–7 s |
| 25 | 0.890 / 0.865 | ~5 s |
| 50 | 0.884 / 0.877 | ~6 s |
| 100 | 0.883 / 0.885 | ~6–8 s |

Saturates at 25 steps; seeds agree once converged. CPU potential
minimum: TM 0.44 in seconds; basin hopping (40 hops): 0.56. The
sampler's 25-step point (0.89, ~5 s GPU) dominates both. TTC beyond
convergence buys nothing — the binding constraint is potential
fidelity (10AF/10CW/10ED unchanged at any budget), not search compute.

## UBS

Adjudication throughput: two-chain forwards are the bottleneck
(~5–45 min/pair depending on length/contention) — no TTC shortcut;
the blend ranking is the cheap prior, the interface test is the
expensive adjudicator. Equal-wall-time comparison favors using the
blend to *select* few pairs rather than testing many.

## Synthesis

Test-time compute helps exactly where the base model's *generative
machinery* is the bottleneck (sampler search: 10FS 0.44→0.89) and
does nothing where the bottleneck is information content (operator
ensembles) or potential fidelity (10AF/10CW). The J-space lesson
generalizes: spend TTC reading the model's response structure
(Jacobian probes, sampler trajectories), not re-solving static
extractions harder.
