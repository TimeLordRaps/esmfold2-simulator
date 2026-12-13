# Bin identification: the 64-bin distogram edges are not in the checkpoint code

## Question

The paper's "Bin calibration is inferred" limitation says the 64 distogram bin
centers are estimated from sequential geometry (affine fit: sequential
neighbors ≈ 3.8 Å, i,i+2 ≈ 6.0 Å) because the checkpoint does not expose them.
Can the exact edges be recovered from the local model code/configs?

## What the code actually contains

- `transformers/models/esmfold2/modeling_esmfold2.py` (miniforge install) and
  the checkpoint's `config.json` (both large and Fast, identical values):
  - `confidence_head.min_dist = 3.25`, `max_dist = 50.75`, `distogram_bins = 39`.
    These define a 39-value `boundaries` buffer (`linspace(3.25, 50.75, 38)`)
    used **only** to bin predicted coordinates for the confidence head's
    pairwise embedding (line 1443: `(rep_distances > boundaries).sum(-1)`).
  - `structure_head.num_distogram_bins = 64` — the distogram head is a plain
    `nn.Linear(pairwise_hidden, 64)`. **No bin-center mapping for the 64 output
    bins exists anywhere in the inference code.** The training-time edges are
    not shipped.
- The confidence-head edges are empirically ruled out for the 64-bin head:
  expected sequential-neighbor distance would be 11.4 Å (crystal: 3.81 Å).

## Empirical identification (ubiquitin, 1UBQ crystal)

Regressing crystal Cα distance on argmax bin index over all 2,850 pairs
(large-MSA and Fast logits agree to 3 decimal places):

- slope = 0.340 Å/bin, intercept = 1.23 Å → implied edges ≈ [1.06, 22.84] Å
- RMSE of the linear fit = 2.15 Å (the head's own predictive spread)
- sequential argmax bins: offset1 = 10.5, offset2 = 15.4, offset3 = 21.6,
  offset4 = 26.6 — consistent with the fitted slope

The saved pipeline bins (2.0–22.0 Å, width 0.317) are close to but not equal
to the regressed edges. Note the paper text describes the calibration as
[−1.1, 27.5] Å; the saved `bins` array in `delta_potentials.npz` is actually
2.0–22.0 Å. (Documentation drift, corrected in the paper.)

## Does it matter? Re-minimization test

Minimizing the large-MSA and Fast potentials with saved vs regressed edges
(400 steps, chain weight 10):

| arm | edges | corr vs crystal | Rg (Å) | seq1 (Å) |
|---|---|---|---|---|
| large_msa | saved 2–22 | 0.9393 | 11.72 | 4.97 |
| large_msa | regressed | 0.9390 | 11.88 | 4.73 |
| fast | saved 2–22 | 0.9394 | 11.70 | 4.99 |
| fast | regressed | 0.9425 | 11.84 | 4.76 |

Crystal Rg = 11.49 Å. Edge choice moves Rg by ≤0.2 Å and corr by ≤0.003 —
**bin mis-calibration is not the source of the expansion bias.** (Distance-
matrix correlation is affine-invariant, so corr cannot identify edges at all;
only absolute scale diagnostics — Rg, sequential distances — can, and they
say the saved edges are already near-optimal.)

## Convergence check (the real expansion story)

The paper reports Rg 13.9 Å at 150 steps. Re-running the same protocol:

| chain weight | steps | corr | Rg (Å) | seq1 (Å) |
|---|---|---|---|---|
| 10 | 150 | 0.9372 | 11.43 | 4.98 |
| 10 | 400 | 0.9393 | 11.72 | 4.97 |
| 10 | 1500 | 0.9374 | 11.75 | 4.98 |
| 100 | 150 | 0.8816 | 11.05 | 3.98 |
| 100 | 400 | 0.9429 | 11.41 | 3.97 |
| 100 | 1500 | 0.9455 | 11.67 | 3.97 |

At the paper's own protocol (150 steps, cw=10) Rg is 11.43 Å, not 13.9 Å —
the 13.9 figure came from the earlier `minimize_with_chain` (numerical
gradient) path or a different init. The residual expansion is in sequential
distances (4.97 vs 3.81 Å at cw=10), which chain weight 100 fixes (3.97 Å)
at a small corr cost at 150 steps but a corr *gain* at convergence
(0.9455, the best seen). So: the potential's minima are mildly expanded
locally (sequential geometry), not globally; Rg is essentially correct.

## Verdict

- Exact 64-bin edges: **not recoverable from shipped code** (only the
  confidence head's 39 boundaries are exposed, and they are a different
  binning). Empirical regression gives [1.06, 22.84] Å.
- Impact: negligible. Saved edges (2–22 Å) are within noise of optimal;
  neither edge set explains the expansion bias.
- The expansion bias itself was overstated in the paper (13.9 Å Rg): at the
  stated protocol Rg = 11.4–11.7 Å vs crystal 11.49 Å. The real residual is
  sequential-distance inflation at low chain weight, cured by cw=100.
- Paper updated accordingly (bin-calibration and expansion-bias bullets,
  calibration range in Methods).
