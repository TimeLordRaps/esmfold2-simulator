# Hard-target MSA test: MSA conditioning does not rescue minimization failures

## Question

The crambin panel result showed the MSA-delta correction rescuing a
single-sequence failure (1CRN: Fast TM 0.146 → Fast+Δ 0.645 ≈
large-MSA 0.647). Does MSA conditioning also rescue the post-cutoff
fold-recovery failures, where single-sequence potential minima land in
wrong topologies? Test: large_single vs large_msa on nine post-cutoff
targets (eight failures from the n=30 expansion + one success control),
plus Fast+Δ arms on 10FS (cached Fast logits).

## Results

| PDB | L | depth | TM single | TM MSA | ΔTM | Ecorr single | Ecorr MSA |
|---|---|---|---|---|---|---|---|
| 10FS | 172 | 159 | 0.435 | 0.431 | −0.004 | 0.811 | 0.812 |
| 10DT | 177 | 158 | 0.425 | 0.357 | −0.068 | 0.777 | 0.791 |
| 10FJ | 185 | 37 | 0.414 | 0.352 | −0.062 | 0.809 | 0.809 |
| 10GA | 177 | 159 | 0.415 | 0.367 | −0.048 | — | — |
| 10FV | 177 | 158 | 0.375 | 0.354 | −0.021 | — | — |
| 10BR | 204 | 8 | 0.346 | 0.278 | −0.068 | — | — |
| 10ED | 58 | 1 | 0.086 | 0.099 | +0.013 | — | — |
| 10GJ | 135 | 223 | 0.091 | 0.073 | −0.018 | 0.558 | 0.552 |
| 10CZ | 151 | 92 | 0.876 | 0.875 | −0.001 | — | — |

Fast arms on 10FS: Fast 0.436 → Fast+Δ0.5 0.435 → Fast+Δ1.0 0.409.

## Interpretation

1. **MSA conditioning never rescues these failures** and usually hurts
   slightly (mean ΔTM −0.034 over the eight failures), despite deep
   MSAs (depth 37–223; 10ED depth 1 is the Δ≡0 case).
2. **The potentials are equally accurate**: expected-distance
   correlation vs crystal is the same for single and MSA potentials
   (10DT 0.777→0.791, 10FJ 0.809→0.809, 10FS 0.811→0.812, 10GJ
   0.558→0.552). The failures are not potential defects that MSA
   information can fix — the expected geometry is comparably (in)accurate
   either way, and the minima land in wrong topologies regardless.
   Slightly worse MSA minima despite equal expected accuracy suggest
   distribution-shape differences shift the minima.
3. **The Δ rescue regime is thereby bounded**: Δ/MSA helps when the
   single-sequence *potential* is wrong (crambin: single expected
   geometry poor, MSA fixes it). When the single-sequence potential is
   already moderately accurate (expected corr ≈ 0.8) but minimization
   fails topologically, neither MSA conditioning, Δ correction, nor
   multi-start ensembling (tested separately) rescues the fold. The
   bottleneck for hard targets is global search — exactly what the
   checkpoint's diffusion sampler provides and local minimization
   cannot.

## UniRef30 rerun: deeper MSAs change nothing

The 103GB UniRef30 tarball was streamed (parallel range chunks,
length-filtered 30–400aa and deduped on the fly; 119M sequences
captured before disk limits stopped the stream at ~55%; a 50M-record
subset was indexed). MSAs rebuilt against this DB (depths: 257 capped
for seven targets, 227 for 10BR vs Swiss-Prot 8, 102 for 10ED vs 1):

| PDB | SP depth | UR depth | TM single | TM MSA (SP) | TM MSA (UR) |
|---|---|---|---|---|---|
| 10FS | 159 | 257 | 0.435 | 0.431 | 0.416 |
| 10DT | 158 | 257 | 0.426 | 0.357 | 0.387 |
| 10FJ | 37 | 257 | 0.416 | 0.352 | 0.360 |
| 10GA | 159 | 257 | 0.418 | 0.367 | 0.372 |
| 10FV | 158 | 257 | 0.376 | 0.354 | 0.357 |
| 10BR | 8 | 227 | 0.333 | 0.278 | 0.242 |
| 10ED | 1 | 102 | 0.089 | 0.099 | 0.089 |
| 10GJ | 223 | 257 | 0.087 | 0.073 | 0.085 |
| 10CZ | 92 | 257 | 0.877 | 0.875 | 0.877 |

Mean ΔTM (MSA − single) over the eight failures: Swiss-Prot −0.0341,
UniRef30 −0.0342 — identical. Expected-distance accuracy is likewise
unchanged (e.g. 10DT 0.777 single / 0.787 UniRef-MSA vs 0.791
Swiss-Prot-MSA). **MSA depth is not the limiting factor** for these
failures at any depth tested (1–257); the bound above is a property
of the potentials/minimization, not of MSA construction. Raw data:
`uniref_hard_results.json`; harness: `scripts/uniref_hard_test.py`.

## Caveats

- MSAs are Swiss-Prot-limited in the main table (local builder);
  the UniRef30 rerun above removes that caveat for these targets.
- Fast+Δ measured on one target (10FS) due to Fast forward cost
  (~30 min/entry at L≈170 on the shared GPU); the large-only arms
  bound the same question because Δ approximates the MSA potential.
