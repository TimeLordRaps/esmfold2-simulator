"""ESMFold2 Simulator: zero-SGD, trace-gated simulator extraction from Biohub's ESMFold2.

Building on weight-compiled execution (Zhang et al., 2026; Lindner et al., 2023)
and distogram-to-energy conversion (trRosetta; Yang et al., 2020):

NumPy specification (energy.py) -> exact torch replay behind a fail-closed
trace gate (torch_energy.py) -> measured-structure scoring (geometry.py),
with negative controls (controls.py) and an MSA-delta correction that
transfers the large model's MSA conditioning onto the Fast model's
single-sequence potential (delta.py). See README.md for status.
"""

from .controls import confidence_weights, random_potential, shuffled_potential
from .delta import apply_delta, direct_large_potential, fast_correction, gate_alpha, msa_delta
from .energy import (
    PairwiseEnergy,
    chain_bond_energy,
    minimize_energy,
    minimize_fast,
    minimize_with_chain,
    mutate_residue_profile,
    perturb_mutation,
    perturb_mutation_fast,
)
from .geometry import (
    classical_mds,
    distance_matrix_correlation,
    kabsch_align,
    radius_of_gyration,
    rmsd,
    sequential_distances,
    structure_summary,
)
from .operator import DistogramPotential
from .simulator_v2 import (
    DEFAULT_SAMPLING_STEPS,
    PerturbationResult,
    V2Result,
    compare_trajectories,
    extract_distogram_and_sample,
    normalize_sequence_input,
    perturb_trajectory,
    sample_structure,
    simulate_v2,
)
from .torch_energy import passes_trace_spec, torch_gradient, verify_torch_replay

__all__ = [
    "__version__",
    "DEFAULT_SAMPLING_STEPS",
    "DistogramPotential",
    "PairwiseEnergy",
    "PerturbationResult",
    "apply_delta",
    "chain_bond_energy",
    "classical_mds",
    "compare_trajectories",
    "confidence_weights",
    "direct_large_potential",
    "distance_matrix_correlation",
    "extract_distogram_and_sample",
    "fast_correction",
    "gate_alpha",
    "kabsch_align",
    "minimize_energy",
    "minimize_fast",
    "minimize_with_chain",
    "msa_delta",
    "mutate_residue_profile",
    "normalize_sequence_input",
    "passes_trace_spec",
    "perturb_mutation",
    "perturb_mutation_fast",
    "perturb_trajectory",
    "radius_of_gyration",
    "random_potential",
    "rmsd",
    "sequential_distances",
    "shuffled_potential",
    "simulate_v2",
    "sample_structure",
    "structure_summary",
    "torch_gradient",
    "V2Result",
    "verify_torch_replay",
]
__version__ = "0.2.0"
