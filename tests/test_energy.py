"""Energy-landscape specification tests (CPU, synthetic potentials)."""

from __future__ import annotations

import numpy as np

from esmfold2_simulator.energy import PairwiseEnergy, chain_bond_energy, minimize_energy, minimize_with_chain, perturb_mutation


def _synthetic_potential(length: int, seed: int = 0) -> PairwiseEnergy:
    rng = np.random.default_rng(seed)
    bins = np.linspace(2.0, 20.0, 18)
    # Random smooth-ish logits: peaked at a random preferred distance per pair.
    pref = rng.uniform(3.0, 15.0, size=(length, length))
    pref = 0.5 * (pref + pref.T)
    logits = -((bins[None, None, :] - pref[:, :, None]) ** 2) / 4.0
    return PairwiseEnergy(bins, logits)


def test_energy_minimization_decreases() -> None:
    pot = _synthetic_potential(8)
    rng = np.random.default_rng(1)
    coords0 = rng.normal(scale=5.0, size=(8, 3))
    coords, trace = minimize_energy(pot, coords0, steps=30, lr=0.02)
    assert trace[-1] < trace[0]
    assert coords.shape == (8, 3)


def test_mutation_perturbation_displaces() -> None:
    wt = _synthetic_potential(8, seed=0)
    mut = _synthetic_potential(8, seed=2)
    rng = np.random.default_rng(1)
    coords0 = rng.normal(scale=5.0, size=(8, 3))
    coords_wt, _ = minimize_energy(wt, coords0, steps=30, lr=0.02)
    _, disp = perturb_mutation(wt, mut, coords_wt, steps=30, lr=0.02)
    assert disp.shape == (8,)
    assert np.all(disp >= 0)
    assert disp.max() > 0


def test_identical_potential_zero_displacement() -> None:
    wt = _synthetic_potential(6, seed=0)
    rng = np.random.default_rng(1)
    coords0 = rng.normal(scale=5.0, size=(6, 3))
    coords_wt, _ = minimize_energy(wt, coords0, steps=30, lr=0.02)
    _, disp = perturb_mutation(wt, wt, coords_wt, steps=5, lr=0.02)
    # Same potential, starting at its minimum: displacement ~ 0.
    assert disp.max() < 0.5


def test_chain_bond_penalty_zero_at_target() -> None:
    coords = np.array([[0.0, 0, 0], [3.8, 0, 0], [7.6, 0, 0]])
    assert chain_bond_energy(coords) == 0.0


def test_minimize_with_chain_preserves_bonds() -> None:
    pot = _synthetic_potential(8)
    rng = np.random.default_rng(1)
    coords0 = rng.normal(scale=5.0, size=(8, 3))
    coords, trace = minimize_with_chain(pot, coords0, steps=30, lr=0.02)
    d = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
    assert float(np.mean(np.abs(d - 3.8))) < 2.0
    assert trace[-1] < trace[0]
