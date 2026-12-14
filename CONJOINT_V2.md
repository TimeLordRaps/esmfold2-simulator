# Conjoint v2: cross-application matrix + materials joint test

## Step-count fine sweep (sampler_steps_fine.py)

Knee is at **12–16 steps**, not 25: 10FS TM 0.868@12, 0.893@16, flat
0.886–0.895 through 60; ubiquitin 0.788@12 → 0.792@16, flat after.
26/32/40 are equivalent to 25. The earlier "10 steps garbage" was
seed/target-specific (ubiquitin seed variance), not a threshold.
Steps are nearly free (4.3–5.0 s at L=172; trunk dominates).

## CellSim-as-verifier feasibility (final-vector proxy, n=138)

corr(CellSim↔generated agreement, generated accuracy) = **+0.547**;
bottom-quartile agreement trajectories score +0.242 accuracy vs
top-quartile +0.632. CellSim consistency predicts when the generative
model is right — the verifier signal exists. (Prefix-level test needs
fresh token-captured generation; cached trajectories store only token
counts, ~147 s/knockdown generation time on the original machine.)

Verifier design (next build): shotgun per-token candidates (batched
sampling) → CellSim consistency reward per prefix → beam/MCTS with
backtracking on low-consistency prefixes. J-space analog: score
candidates by the Jacobian operator's response (poised-to-output
structure), not embedding geometry.

## Materials joint test (MACE-MP small, carbon-only Cα, ubiquitin)

| Configuration | MACE energy |
|---|---|
| crystal 1UBQ | −141.4 eV |
| our potential minimum | −143.2 eV |
| decoy (crystal + 3Å noise) | −122.0 eV |
| mirror crystal | −141.4 eV (chirality-blind, expected) |

MACE energy discriminates coarsely (native-like ≪ decoy by ~20 eV) but
does not finely rank crystal vs our near-native minimum (Δ1.8 eV,
wrong direction). Materials potential as *verifier* (reject decoys):
viable. As fine potential replacement: no (at Cα-carbon resolution,
OOD for a crystal-trained model). Decisive extension: 10ED/10AF
crystal-vs-wrong-basin ranking (needs GPU forwards for the minima).

## Conjoint matrix status

| Direction | Result |
|---|---|
| ESM v1 → CellSim v1 | Negative (Exp 2: protein geometry doesn't transfer to co-regulation) |
| CellSim v1 → ESM v1 (complex prior) | Positive (Exp 3 AUROC 0.889; UBS v2 loop) |
| Sampler v2 → search failures | Positive (10FS 0.44→0.89) |
| Jacobian op v2 → CellSim | Positive (+0.235 vs +0.156) |
| CellSim verifier → CellGemma+ | Feasible (corr +0.547 proxy) |
| MACE → ESM-Sim potential | Coarse verifier only |
| Sampler v2 → CellSim / Jacobian → ESM | Untested (next) |
