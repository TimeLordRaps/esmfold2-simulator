# Energy diagnostic: search vs potential failures

Decisive partition of post-cutoff failures. For each target: large-single
potential; E_min = energy of the MDS-init minimum; E_crystal_min = energy
after minimizing from the crystal Cα trace (the crystal basin's floor).
If E_crystal_min < E_min, the crystal basin is lower and the failure is a
**search** problem (better global optimization could rescue it). If
E_crystal_min > E_min, the potential itself prefers the wrong fold
(**potential** problem; no search can help).

Script: session `energy_diagnostic.py` (large-single bf16 trunk, 800 steps,
chain weight 10, subset-mapped energies).

| Target | TMbest | E_min | E_crystal_min | Ratio | Verdict |
|---|---|---|---|---|---|
| 10AF | 0.235 | 90,796 | 160,493 | 1.77 | Potential |
| 10CW | 0.290 | 78,846 | 92,874 | 1.18 | Potential |
| 10GJ | 0.080 | 31,036 | 31,518 | 1.02 | Marginal (near-degenerate) |
| 10FS | 0.440 | 69,108 | 58,063 | 0.84 | **Search** |
| 10ED | 0.090 | 9,516 | 8,021 | 0.84 | **Search** |
| 10CZ | 0.876 | 55,446 | 55,397 | 1.00 | Success (found min = crystal basin) |
| 10BV | 0.864 | 181,706 | 173,048 | 0.95 | Success (near-native basin) |

## Reading

- Failures split 2 potential / 2 search / 1 marginal. The earlier
  "minimization-level" label (from identical single-vs-MSA expected
  accuracy) conflated the two classes.
- The K=16 ensemble negative was measured on 10AF/10CW (both potential
  problems here) — consistent: ensembling cannot fix a potential whose
  global minimum is the wrong fold.
- Search-class failures (10FS, 10ED) are the actionable improvement axis:
  the crystal basin is ~16% lower, so stronger global search (annealing,
  basin hopping, longer schedules) could in principle rescue them.

## Basin-hopping follow-up (search_rescue.py)

40 hops (smooth random kicks 1–8Å RMS + 400-step re-minimization,
accept-if-lower) from the MDS minimum:

| Target | Start TM | Final E | Crystal floor | Final TM | Peak TM | Outcome |
|---|---|---|---|---|---|---|
| 10FS | 0.435 | 58,203 | 58,175 | 0.563 | 0.597 | **Rescued** — converged to crystal basin |
| 10ED | 0.087 | 7,850 | 8,137 | 0.100 | 0.179 | Not rescued — found a *third* basin below the crystal floor |

10FS confirms the search class is rescuable by stronger global search.
10ED refines it: hopping descended below the crystal basin into a
different wrong basin, so at the global level 10ED is a potential
failure (the potential's global minimum is wrong) whose MDS minimum
merely wasn't even that. Basin hopping is therefore a genuine ESM-Sim
improvement for the search class, with the caveat that energy alone
cannot distinguish the crystal basin from a lower wrong basin.
- Potential-class failures need better potentials; MSA depth does not
  provide them (hard-target bound, UniRef30-confirmed).
- Successes confirm the diagnostic: found minima sit at the crystal basin.
