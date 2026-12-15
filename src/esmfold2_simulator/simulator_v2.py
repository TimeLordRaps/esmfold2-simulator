"""ESM-Sim v2: generative sampler-as-simulator with fail-closed certification.

v1 (energy.py) reads the confidence head's distogram as a static pairwise
potential and minimizes it. That extraction is information-limited: the
minimizer cannot escape the potential's basin structure, so search-class
failures (crystal basin lower in energy than the found minimum) are
unfixable by construction.

v2 uses the model's own generative machinery -- the diffusion sampler
(``fold()``) -- as the simulator core. Measured behavior (SAMPLER_V2.md,
TTC_SCALING.md):

- Step-count knee at 12-16 sampling steps (flat to 60); steps are nearly
  free because the trunk forward dominates wall time. Default: 16.
- The sampler rescues search-class failures (10FS: TM 0.44 -> 0.883) and
  leaves potential-class failures unchanged (10AF/10CW/10ED/10GJ), exactly
  matching the energy-diagnostic taxonomy. It descends the same potential
  family, so it cannot fix a defective potential -- and does not claim to.

The v2 contract is fail-closed, mirroring certificate.py: a structure is
returned only with a certificate status. CERTIFIED requires the SDP
lower-bound gap to close within tolerance; otherwise the result is
INDETERMINATE and coords are withheld. The sampler proposes; the
certificate disposes.

Modes:
- ``sample``: diffusion sampler only (fast, generative).
- ``sample_then_certify``: sampler proposal scored against the v1
  potential, then certified; INDETERMINATE unless the gap closes.
- ``minimize_then_certify``: v1 potential minimization + certificate
  (the v1 path, gated).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .certificate import Certificate, certified_minimize
from .energy import PairwiseEnergy, minimize_fast

# Measured step-count knee (sampler_steps_fine.py): TM flat from 12-16
# steps to 60 on both 10FS and ubiquitin. 16 is the default; 10 steps was
# seed-specific garbage on ubiquitin, not a general floor.
DEFAULT_SAMPLING_STEPS = 16


@dataclass
class V2Result:
    """Fail-closed v2 simulation result."""

    status: str  # CERTIFIED | INDETERMINATE | SAMPLED_UNCERTIFIED
    coords: np.ndarray | None  # None unless CERTIFIED (or SAMPLED_UNCERTIFIED)
    mode: str
    sampling_steps: int | None = None
    plddt_mean: float | None = None
    ptm: float | None = None
    energy: float | None = None  # v1-potential energy of returned coords
    certificate: Certificate | None = None
    notes: list[str] = field(default_factory=list)


def _load_sampler_model(model_path: str, device: str = "cuda"):
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    return EsmFold2Model.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).eval().to(device)


def sample_structure(
    sequence: str,
    model_path: str,
    steps: int = DEFAULT_SAMPLING_STEPS,
    seed: int = 0,
    device: str = "cuda",
    model=None,
) -> tuple[np.ndarray, float, float]:
    """Run the diffusion sampler; return (CA coords, mean pLDDT, pTM).

    bf16 trunk-only is mandatory: fp32 trunk at L=76 took 532s vs 2.6s
    bf16 (SDPA pathology, measured). Steps beyond the 12-16 knee buy
    nothing; the trunk dominates wall time.
    """
    import torch
    from transformers.models.esmfold2.protein_utils import prepare_protein_features

    own_model = model is None
    if own_model:
        model = _load_sampler_model(model_path, device=device)
    feats = prepare_protein_features(sequence, device=model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.fold(
            attention_mask=feats["attention_mask"],
            asym_id=feats["asym_id"],
            mol_type=feats["mol_type"],
            distogram_atom_idx=feats["distogram_atom_idx"],
            num_diffusion_samples=1,
            num_sampling_steps=steps,
            **{
                k: v
                for k, v in feats.items()
                if k not in ("attention_mask", "asym_id", "mol_type", "distogram_atom_idx")
            },
        )
    idx = feats["distogram_atom_idx"][0].detach().cpu().numpy()
    ca = out.sample_atom_coords[0][idx].detach().float().cpu().numpy()
    return ca, float(out.plddt.mean()), float(out.ptm)


def simulate_v2(
    sequence: str,
    energy: PairwiseEnergy,
    model_path: str | None = None,
    mode: str = "sample_then_certify",
    steps: int = DEFAULT_SAMPLING_STEPS,
    seed: int = 0,
    tol: float = 1.0,
    device: str = "cuda",
    model=None,
) -> V2Result:
    """Run the v2 simulator fail-closed.

    ``sample`` returns SAMPLED_UNCERTIFIED coords (a proposal, not a
    claim). ``sample_then_certify`` and ``minimize_then_certify`` return
    CERTIFIED coords only when the certificate gap closes within ``tol``;
    otherwise INDETERMINATE with coords withheld.
    """
    if mode == "sample":
        if model_path is None and model is None:
            raise ValueError("sample mode needs model_path or a loaded model")
        ca, plddt, ptm = sample_structure(
            sequence, model_path or "", steps=steps, seed=seed, device=device, model=model
        )
        return V2Result(
            status="SAMPLED_UNCERTIFIED",
            coords=ca,
            mode=mode,
            sampling_steps=steps,
            plddt_mean=plddt,
            ptm=ptm,
            energy=float(energy.total_energy(ca)),
            notes=["sampler proposal; not certified against the potential"],
        )

    if mode == "minimize_then_certify":
        from .geometry import classical_mds, fix_handedness
        from .operator import DistogramPotential

        expected = DistogramPotential(energy.bins, energy.logits).expected_distance()
        coords0 = classical_mds(expected)
        coords0, _info = fix_handedness(coords0, expected)
        cert = certified_minimize(energy, coords0, tol=tol)
        return V2Result(
            status=cert.status,
            coords=cert.coords,
            mode=mode,
            energy=cert.energy,
            certificate=cert,
            notes=[f"bound={cert.bound_name} gap={cert.gap:.1f} tol={tol}"],
        )

    if mode == "sample_then_certify":
        if model_path is None and model is None:
            raise ValueError("sample_then_certify needs model_path or a loaded model")
        ca, plddt, ptm = sample_structure(
            sequence, model_path or "", steps=steps, seed=seed, device=device, model=model
        )
        e_sample = float(energy.total_energy(ca))
        # Certificate needs a minimization incumbent; run v1 minimization
        # from the sampler proposal so the gap measures the sampler basin
        # against the rigorous lower bound, not an unrelated local min.
        cert = certified_minimize(energy, ca, tol=tol)
        notes = [
            f"sampler E={e_sample:.1f} plddt={plddt:.3f} ptm={ptm:.3f}",
            f"bound={cert.bound_name} gap={cert.gap:.1f} tol={tol}",
        ]
        if cert.status == "CERTIFIED":
            return V2Result(
                status="CERTIFIED",
                coords=cert.coords,
                mode=mode,
                sampling_steps=steps,
                plddt_mean=plddt,
                ptm=ptm,
                energy=cert.energy,
                certificate=cert,
                notes=notes,
            )
        return V2Result(
            status="INDETERMINATE",
            coords=None,
            mode=mode,
            sampling_steps=steps,
            plddt_mean=plddt,
            ptm=ptm,
            energy=cert.energy,
            certificate=cert,
            notes=notes + ["coords withheld: certificate gap did not close"],
        )

    raise ValueError(f"unknown mode: {mode!r} (expected sample|sample_then_certify|minimize_then_certify)")
