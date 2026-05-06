"""Tests for prg.classes.pmm_simulator."""

from __future__ import annotations

import numpy as np

from prg.classes.pmm_simulator import PMMSimulator1D


class TestSimulator:
    def test_seed_is_deterministic(self, pmm_params) -> None:
        a = PMMSimulator1D(pmm_params, n_samples=20)
        a.set_seed(42)
        traj_a = np.array(list(a.simulate_generator()))

        b = PMMSimulator1D(pmm_params, n_samples=20)
        b.set_seed(42)
        traj_b = np.array(list(b.simulate_generator()))

        np.testing.assert_array_equal(traj_a, traj_b)

    def test_different_seeds_diverge(self, pmm_params) -> None:
        a = PMMSimulator1D(pmm_params, n_samples=20)
        a.set_seed(1)
        traj_a = np.array(list(a.simulate_generator()))

        b = PMMSimulator1D(pmm_params, n_samples=20)
        b.set_seed(2)
        traj_b = np.array(list(b.simulate_generator()))

        assert not np.allclose(traj_a, traj_b)

    def test_output_shape(self, pmm_params) -> None:
        sim = PMMSimulator1D(pmm_params, n_samples=50)
        traj = np.array(list(sim.simulate_generator()))
        assert traj.shape == (50, 2)

    def test_empirical_mean_close_to_zero(self, pmm_params) -> None:
        """Loose ergodic check: a long trajectory should hover around mean 0.

        The fixture model has |eig(A)| ≈ 0.995 so its mixing time is long;
        20k samples is a sanity check, not a tight estimator.
        """
        sim = PMMSimulator1D(pmm_params, n_samples=20_000)
        # Average over a few seeds to keep the test deterministic-ish.
        means = []
        for s in (123, 456, 789, 12345, 67890):
            sim.set_seed(s)
            traj = np.array(list(sim.simulate_generator()))
            means.append(traj.mean(axis=0))
        avg = np.mean(means, axis=0)
        assert abs(avg[0]) < 0.5
        assert abs(avg[1]) < 0.5

    def test_empirical_variance_in_expected_range(self, pmm_params) -> None:
        """The marginal variance should stay in a sensible neighbourhood of 1."""
        sim = PMMSimulator1D(pmm_params, n_samples=20_000)
        sim.set_seed(42)
        traj = np.array(list(sim.simulate_generator()))
        var = traj.var(axis=0)
        # Slow-mixing model → wide tolerance on a single 20k window.
        assert 0.3 < var[0] < 2.5
        assert 0.3 < var[1] < 2.5

    def test_generate_new_seed_changes_seed(self, pmm_params) -> None:
        sim = PMMSimulator1D(pmm_params, n_samples=5)
        first = sim.get_seed()
        sim.generate_new_seed()
        assert sim.get_seed() != first
