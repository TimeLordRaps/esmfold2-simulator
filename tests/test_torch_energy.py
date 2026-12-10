"""Torch replay trace-gate tests (CPU, synthetic potentials)."""

from __future__ import annotations

import numpy as np
import pytest

from esmfold2_simulator.energy import PairwiseEnergy
from esmfold2_simulator.torch_energy import passes_trace_spec, torch_gradient, verify_torch_replay


def _synthetic_potential(length: int = 8, seed: int = 0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 20.0, 18)
    pref = rng.uniform(3.0, 15.0, size=(length, length))
    pref = 0.5 * (pref + pref.T)
    logits = -((bins[None, None, :] - pref[:, :, None]) ** 2) / 4.0
    return PairwiseEnergy(bins, logits)


def _probes(length: int = 8) -> list[np.ndarray]:
    rng = np.random.default_rng(5)
    return [rng.normal(scale=5.0, size=(length, 3)) for _ in range(3)]


def test_torch_gradient_matches_analytic() -> None:
    pot = _synthetic_potential()
    coords = _probes()[0]
    diff = np.abs(torch_gradient(pot, coords) - pot.analytic_gradient(coords)).max()
    assert diff < 1e-8


def test_trace_gate_passes() -> None:
    pot = _synthetic_potential()
    result = verify_torch_replay(pot, _probes())
    assert result["passed"]
    assert result["max_relative_error"] < 1e-2
    assert result["min_correlation"] > 0.99


def test_passes_trace_spec_true() -> None:
    assert passes_trace_spec(_synthetic_potential(), _probes())


def test_trace_gate_fail_closed_on_impossible_tolerance() -> None:
    pot = _synthetic_potential()
    with pytest.raises(RuntimeError):
        verify_torch_replay(pot, _probes(), rel_tol=0.0, corr_tol=1.0)
