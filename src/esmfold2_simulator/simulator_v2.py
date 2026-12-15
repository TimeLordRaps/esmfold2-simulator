"""ESM-Sim v2: generative sampler-as-simulator with multi-chain complexes, trajectory perturbations, and fail-closed certification.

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
- The sampler rescues search-class failures (10FS: TM 0.44 -> 0.892) and
  leaves potential-class failures unchanged (10AF/10CW/10ED/10GJ), exactly
  matching the energy-diagnostic taxonomy. It descends the same potential
  family, so it cannot fix a defective potential -- and does not claim to.
- Supports single chains (``str``) and multi-chain complexes (``Sequence[str]``)
  by setting ``asym_id``/``entity_id`` per chain and masking sequential
  chain-bond terms at ``chain_breaks``.
- Supports matched-seed trajectory perturbations (``perturb_trajectory``) for
  mutants and ligand/partner additions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .certificate import Certificate, certified_minimize
from .energy import PairwiseEnergy
from .geometry import kabsch_align, rmsd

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
    chain_breaks: tuple[int, ...] = ()
    notes: list[str] = field(default_factory=list)


@dataclass
class PerturbationResult:
    """Matched-seed trajectory perturbation comparison (WT vs perturbed)."""

    wt_coords: np.ndarray
    mut_coords: np.ndarray
    aligned_mut_coords: np.ndarray
    per_residue_shift: np.ndarray
    ca_rmsd: float
    max_shift: float
    max_shift_residue: int
    wt_plddt: float
    mut_plddt: float
    wt_ptm: float
    mut_ptm: float
    chain_breaks: tuple[int, ...] = ()
    notes: list[str] = field(default_factory=list)


def normalize_sequence_input(
    sequence: str | Sequence[str],
) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Normalize single-chain str or multi-chain Sequence[str].

    Returns ``(concat_seq, chain_lengths, chain_breaks)``.
    """
    if isinstance(sequence, str):
        chains = [sequence.strip()]
    else:
        chains = [str(s).strip() for s in sequence]
    if not chains or any(not c for c in chains):
        raise ValueError("sequence must be a non-empty amino acid string or list of non-empty chains")
    lengths = tuple(len(c) for c in chains)
    breaks: list[int] = []
    acc = 0
    for ln in lengths[:-1]:
        acc += ln
        breaks.append(acc)
    return "".join(chains), lengths, tuple(breaks)


def _prepare_features(sequence: str | Sequence[str], device):
    import torch
    from transformers.models.esmfold2.protein_utils import prepare_protein_features

    concat_seq, lengths, breaks = normalize_sequence_input(sequence)
    feats = prepare_protein_features(concat_seq, device=device)
    if len(lengths) > 1:
        asym = torch.empty(len(concat_seq), dtype=feats["asym_id"].dtype, device=device)
        ent = torch.empty(len(concat_seq), dtype=feats["entity_id"].dtype, device=device) if "entity_id" in feats else None
        cur = 0
        for cid, ln in enumerate(lengths):
            asym[cur:cur + ln] = cid
            if ent is not None:
                ent[cur:cur + ln] = cid
            cur += ln
        feats["asym_id"] = asym.unsqueeze(0) if feats["asym_id"].ndim == 2 else asym
        if ent is not None:
            feats["entity_id"] = ent.unsqueeze(0) if feats["entity_id"].ndim == 2 else ent
    return feats, breaks


def _load_sampler_model(model_path: str, device: str = "cuda"):
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    return EsmFold2Model.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).eval().to(device)


def extract_distogram_and_sample(
    sequence: str | Sequence[str],
    model_path: str,
    steps: int = DEFAULT_SAMPLING_STEPS,
    seed: int = 0,
    device: str = "cuda",
    model=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, tuple[int, ...]]:
    """Run ``fold()`` once; return ``(CA coords, distogram_logits, plddt_per_res, ptm, chain_breaks)``."""
    import torch

    own_model = model is None
    if own_model:
        model = _load_sampler_model(model_path, device=device)
    feats, breaks = _prepare_features(sequence, device=model.device)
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
    dist_logits = out.distogram_logits[0].detach().float().cpu().numpy()
    plddt = out.plddt[0].detach().float().cpu().numpy()
    return ca, dist_logits, plddt, float(out.ptm), breaks


def sample_structure(
    sequence: str | Sequence[str],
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
    ca, _, plddt, ptm, _ = extract_distogram_and_sample(
        sequence, model_path, steps=steps, seed=seed, device=device, model=model
    )
    return ca, float(plddt.mean()), ptm


def compare_trajectories(
    wt_coords: np.ndarray,
    mut_coords: np.ndarray,
    *,
    wt_plddt: float = 0.0,
    mut_plddt: float = 0.0,
    wt_ptm: float = 0.0,
    mut_ptm: float = 0.0,
    chain_breaks: tuple[int, ...] = (),
    notes: list[str] | None = None,
) -> PerturbationResult:
    """Align matched-seed trajectories with Kabsch and measure residue-level shifts."""
    wt = np.asarray(wt_coords, dtype=np.float64)
    mut = np.asarray(mut_coords, dtype=np.float64)
    if wt.shape != mut.shape or wt.ndim != 2 or wt.shape[1] != 3:
        raise ValueError(f"wt_coords and mut_coords must have matching (L, 3) shapes, got {wt.shape} vs {mut.shape}")
    aligned_mut = kabsch_align(mut, wt)
    shifts = np.linalg.norm(aligned_mut - wt, axis=-1)
    max_idx = int(np.argmax(shifts))
    return PerturbationResult(
        wt_coords=wt,
        mut_coords=mut,
        aligned_mut_coords=aligned_mut,
        per_residue_shift=shifts,
        ca_rmsd=float(rmsd(aligned_mut, wt)),
        max_shift=float(shifts[max_idx]),
        max_shift_residue=max_idx,
        wt_plddt=float(wt_plddt),
        mut_plddt=float(mut_plddt),
        wt_ptm=float(wt_ptm),
        mut_ptm=float(mut_ptm),
        chain_breaks=chain_breaks,
        notes=list(notes or []),
    )


def perturb_trajectory(
    wt_sequence: str | Sequence[str],
    mut_sequence: str | Sequence[str],
    model_path: str = "",
    *,
    steps: int = DEFAULT_SAMPLING_STEPS,
    seed: int = 0,
    device: str = "cuda",
    model=None,
) -> PerturbationResult:
    """Run matched-seed diffusion trajectories for WT vs perturbed sequence/complex."""
    if not model_path and model is None:
        raise ValueError("perturb_trajectory needs model_path or a loaded model")
    own_model = model is None
    if own_model:
        model = _load_sampler_model(model_path, device=device)

    _, _, wt_breaks = normalize_sequence_input(wt_sequence)
    wt_ca, wt_plddt, wt_ptm = sample_structure(
        wt_sequence, model_path, steps=steps, seed=seed, device=device, model=model
    )
    mut_ca, mut_plddt, mut_ptm = sample_structure(
        mut_sequence, model_path, steps=steps, seed=seed, device=device, model=model
    )
    return compare_trajectories(
        wt_ca,
        mut_ca,
        wt_plddt=wt_plddt,
        mut_plddt=mut_plddt,
        wt_ptm=wt_ptm,
        mut_ptm=mut_ptm,
        chain_breaks=wt_breaks,
        notes=[f"matched_seed={seed} steps={steps}"],
    )


def simulate_v2(
    sequence: str | Sequence[str],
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
    _, _, breaks = normalize_sequence_input(sequence)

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
            chain_breaks=breaks,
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
            chain_breaks=breaks,
            notes=[f"bound={cert.bound_name} gap={cert.gap:.1f} tol={tol}"],
        )

    if mode == "sample_then_certify":
        if model_path is None and model is None:
            raise ValueError("sample_then_certify needs model_path or a loaded model")
        ca, plddt, ptm = sample_structure(
            sequence, model_path or "", steps=steps, seed=seed, device=device, model=model
        )
        e_sample = float(energy.total_energy(ca))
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
                chain_breaks=breaks,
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
            chain_breaks=breaks,
            notes=notes + ["coords withheld: certificate gap did not close"],
        )

    raise ValueError(f"unknown mode: {mode!r} (expected sample|sample_then_certify|minimize_then_certify)")
