# Complex probe: two-chain trunk forward (1BRS barnase+barstar)

Question: does the ESMFold2 trunk accept a two-chain complex, and does the
extracted potential encode interface geometry? (Motivation: the single-chain
SKEMPI ΔΔG test was null; a partner-present test needs interface potentials.)

Method: concatenate entity sequences (barnase 110aa + barstar 89aa),
featurize with `prepare_protein_features`, override `asym_id`/`entity_id`
for chain 2, trunk-only bf16 forward (num_loops=1). Crystal reference:
1BRS mmCIF, bound pair selected by minimum interface distance (chains B+E,
interface min 4.8Å). Joint minimization from MDS of the full expected matrix.

## Results

- Forward runs: distogram logits (199, 199, 64). No code barrier.
- Expected-distance vs crystal correlation: intra-barnase 0.921,
  intra-barstar 0.961, **interface 0.684**.
- Interface expected mean 23.0Å vs crystal 28.0Å (posterior-mean shrinkage);
  expected min 1.7Å is a bin-floor artifact (unphysical).
- Joint minimization: interface corr vs crystal improves to **0.780**;
  minimized interface min 4.3Å (crystal 4.8Å) — chains placed in contact
  at approximately the right interface.

## Reading

The trunk encodes interface geometry in the distogram head, weaker than
intra-chain geometry (0.68 vs 0.92–0.96) but real, and minimization recovers
relative chain placement qualitatively. A partner-present SKEMPI test
(interface ΔE under true mutant potentials) is therefore feasible; given
the single-chain null and the weaker interface signal, expectations should
be modest. This is a feasibility result, not a validated binding predictor.
