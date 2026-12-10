"""Torch replay of the NumPy energy specification, with a fail-closed trace gate.

Program-As-Weights step 2: the compiled (autograd) implementation must
reproduce the NumPy specification's energies and gradients on a probe
trajectory before any biology is scored. The gate mirrors CellSim's
``virtual_cell`` contract: relative error < 1e-2 and correlation > 0.99,
fail-closed (any mismatch raises, nothing is silently accepted).

The energy is piecewise linear in each pairwise distance, so the torch
replay uses the same segment interpolation as the NumPy spec; autograd
then yields the analytic gradient exactly (up to float precision).
"""

from __future__ import annotations

import numpy as np
import torch

from .energy import PairwiseEnergy

SPEC_RELATIVE_ERROR = 1e-2
SPEC_CORRELATION = 0.99


def torch_pair_energy(
    energy: PairwiseEnergy, coords: torch.Tensor
) -> torch.Tensor:
    """Total (upper-triangle) energy at ``coords`` via autograd replay."""
    bins = torch.as_tensor(energy.bins, dtype=coords.dtype, device=coords.device)
    logp = torch.as_tensor(-energy._log_probs(), dtype=coords.dtype, device=coords.device)
    d = torch.cdist(coords, coords)
    idx = torch.clamp(torch.searchsorted(bins, d) - 1, 0, len(bins) - 2)
    lo = bins[idx]
    hi = bins[idx + 1]
    frac = torch.clamp((d - lo) / torch.clamp(hi - lo, min=1e-12), 0.0, 1.0)
    e_lo = torch.gather(logp, -1, idx.unsqueeze(-1)).squeeze(-1)
    e_hi = torch.gather(logp, -1, (idx + 1).unsqueeze(-1)).squeeze(-1)
    pair = (1.0 - frac) * e_lo + frac * e_hi
    if energy.weights is not None:
        w = torch.as_tensor(energy.weights, dtype=coords.dtype, device=coords.device)
        pair = pair * w
    iu = torch.triu_indices(energy.length, energy.length, offset=1, device=coords.device)
    return pair[iu[0], iu[1]].sum()


def torch_gradient(energy: PairwiseEnergy, coords: np.ndarray) -> np.ndarray:
    x = torch.tensor(np.asarray(coords, dtype=np.float64), requires_grad=True)
    total = torch_pair_energy(energy, x)
    (grad,) = torch.autograd.grad(total, x)
    return grad.detach().numpy()


def trace_errors(
    energy: PairwiseEnergy, probe_coords: list[np.ndarray]
) -> tuple[float, float]:
    """(max relative error, min correlation) of torch vs NumPy over probes.

    Compares both energies and gradients flattened across all probes.
    Relative error is max|a-b| / max(1, max|b|) with b the NumPy spec.
    """
    spec_e, torch_e, spec_g, torch_g = [], [], [], []
    for coords in probe_coords:
        spec_e.append(energy.total_energy(coords))
        spec_g.append(energy.analytic_gradient(coords).ravel())
        x = torch.tensor(np.asarray(coords, dtype=np.float64), requires_grad=True)
        total = torch_pair_energy(energy, x)
        torch_e.append(float(total.detach()))
        (g,) = torch.autograd.grad(total, x)
        torch_g.append(g.detach().numpy().ravel())
    spec_e = np.asarray(spec_e); torch_e = np.asarray(torch_e)
    spec_g = np.concatenate(spec_g); torch_g = np.concatenate(torch_g)

    def rel_err(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(a - b).max() / max(1.0, float(np.abs(b).max())))

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
            return 1.0 if np.allclose(a, b) else 0.0
        return float(np.corrcoef(a, b)[0, 1])

    max_rel = max(rel_err(torch_e, spec_e), rel_err(torch_g, spec_g))
    min_corr = min(corr(torch_e, spec_e), corr(torch_g, spec_g))
    return max_rel, min_corr


def passes_trace_spec(
    energy: PairwiseEnergy,
    probe_coords: list[np.ndarray],
    rel_tol: float = SPEC_RELATIVE_ERROR,
    corr_tol: float = SPEC_CORRELATION,
) -> bool:
    max_rel, min_corr = trace_errors(energy, probe_coords)
    return bool(max_rel < rel_tol and min_corr > corr_tol)


def verify_torch_replay(
    energy: PairwiseEnergy,
    probe_coords: list[np.ndarray],
    rel_tol: float = SPEC_RELATIVE_ERROR,
    corr_tol: float = SPEC_CORRELATION,
) -> dict:
    """Fail-closed gate: raises RuntimeError unless the replay passes."""
    max_rel, min_corr = trace_errors(energy, probe_coords)
    ok = max_rel < rel_tol and min_corr > corr_tol
    result = {
        "passed": bool(ok),
        "max_relative_error": max_rel,
        "min_correlation": min_corr,
        "n_probes": len(probe_coords),
    }
    if not ok:
        raise RuntimeError(
            f"torch replay failed trace gate: rel_err={max_rel:.3e} "
            f"(tol {rel_tol}), corr={min_corr:.4f} (tol {corr_tol})"
        )
    return result
