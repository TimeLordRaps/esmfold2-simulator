"""Analytic-gradient minimizer tests (CPU, synthetic potentials)."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.energy import (
    PairwiseEnergy,
    chain_bond_gradient,
    chain_bond_energy,
    minimize_fast,
    mutate_residue_profile,
    perturb_mutation_fast,
)


def _synthetic_potential(length: int = 10, seed: int = 0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 20.0, 18)
    pref = rng.uniform(3.0, 15.0, size=(length, length))
    pref = 0.5 * (pref + pref.T)
    logits = -((bins[None, None, :] - pref[:, :, None]) ** 2) / 4.0
    return PairwiseEnergy(bins, logits)


def _numeric_gradient(energy: PairwiseEnergy, coords: np.ndarray) -> np.ndarray:
    return energy.gradient(coords.copy())


def test_analytic_gradient_matches_numeric() -> None:
    pot = _synthetic_potential()
    coords = np.random.default_rng(1).normal(scale=5.0, size=(10, 3))
    diff = np.abs(pot.analytic_gradient(coords) - _numeric_gradient(pot, coords)).max()
    assert diff < 1e-6


def test_analytic_gradient_weighted_matches_numeric() -> None:
    base = _synthetic_potential()
    rng = np.random.default_rng(2)
    weights = rng.uniform(0.2, 1.0, size=(10, 10))
    pot = PairwiseEnergy(base.bins, base.logits, weights)
    coords = rng.normal(scale=5.0, size=(10, 3))
    diff = np.abs(pot.analytic_gradient(coords) - _numeric_gradient(pot, coords)).max()
    assert diff < 1e-6


def test_chain_bond_gradient_matches_numeric() -> None:
    coords = np.random.default_rng(3).normal(scale=5.0, size=(10, 3))
    eps = 1e-6
    numeric = np.zeros_like(coords)
    probe = coords.copy()
    for a in range(coords.shape[0]):
        for c in range(3):
            orig = probe[a, c]
            probe[a, c] = orig + eps
            fp = chain_bond_energy(probe)
            probe[a, c] = orig - eps
            fm = chain_bond_energy(probe)
            probe[a, c] = orig
            numeric[a, c] = (fp - fm) / (2 * eps)
    diff = np.abs(chain_bond_gradient(coords) - numeric).max()
    assert diff < 1e-5


def test_minimize_fast_decreases_energy() -> None:
    pot = _synthetic_potential()
    coords0 = np.random.default_rng(1).normal(scale=5.0, size=(10, 3))
    coords, trace = minimize_fast(pot, coords0, steps=200, lr=0.05)
    assert trace[-1] < trace[0]
    assert coords.shape == (10, 3)


def test_minimize_fast_with_chain_keeps_bonds() -> None:
    pot = _synthetic_potential()
    coords0 = np.random.default_rng(1).normal(scale=5.0, size=(10, 3))
    coords, _ = minimize_fast(pot, coords0, steps=300, lr=0.05, chain_weight=10.0)
    d = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
    assert float(np.mean(np.abs(d - 3.8))) < 2.0


def test_mutate_residue_profile_symmetrizes() -> None:
    pot = _synthetic_potential()
    new_row = pot.logits[0] + 1.0
    mutated = mutate_residue_profile(pot, 0, new_row)
    np.testing.assert_allclose(mutated.logits[0], new_row)
    np.testing.assert_allclose(mutated.logits[:, 0], new_row)
    np.testing.assert_allclose(mutated.logits[1:, 1:], pot.logits[1:, 1:])


def test_perturb_mutation_fast_localizes() -> None:
    wt = _synthetic_potential(seed=0)
    coords0 = np.random.default_rng(1).normal(scale=5.0, size=(10, 3))
    coords_wt, _ = minimize_fast(wt, coords0, steps=200, lr=0.05)
    mutated = mutate_residue_profile(wt, 3, wt.logits[3] + 5.0)
    _, disp = perturb_mutation_fast(mutated, coords_wt, steps=200, lr=0.05)
    assert disp.shape == (10,)
    assert np.all(disp >= 0)
    assert disp.max() > 0
