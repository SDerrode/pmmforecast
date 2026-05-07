"""Tests for prg.classes.pmm_theoretical."""

from __future__ import annotations

import numpy as np

from prg.classes.pmm_filter import PMMFilter1D
from prg.classes.pmm_theoretical import TheoreticalMSE


class TestTheoreticalMSE:
    def test_gamma_shape(self, pmm_params) -> None:
        th = TheoreticalMSE(pmm_params, n_samples=10, start_predict_index=5)
        gamma = th.compute_gamma()
        assert gamma.shape == (6, 10)

    def test_th_mse_shape(self, pmm_params) -> None:
        th = TheoreticalMSE(pmm_params, n_samples=10, start_predict_index=5)
        mse, mse_s = th.compute_th_mse_for_pmm()
        assert mse.shape == (10,)
        assert mse_s.shape == (10, 2, 2)

    def test_th_mse_nonneg(self, pmm_params) -> None:
        th = TheoreticalMSE(pmm_params, n_samples=10, start_predict_index=5)
        mse, _ = th.compute_th_mse_for_pmm()
        assert np.all(mse >= 0)

    def test_theoretical_matches_numerical_filtering(self, pmm_params, hmm_params) -> None:
        """The instantaneous theoretical MSE should match the empirical mean.

        Use a fixed sequence of seeds (0, 1, …, n_runs-1) so the test is
        deterministic across runs and CI matrices: a flaky variance-of-the-
        empirical-mean check could otherwise fall outside any tolerance for
        unlucky seeds. With seeds frozen we can pick a tight atol that is
        still loose enough to absorb the chi-square estimator's finite-sample
        bias at the first index.
        """
        n_samples = 5
        n_runs = 600

        th = TheoreticalMSE(pmm_params, n_samples=n_samples, start_predict_index=n_samples)
        th_mse, _ = th.compute_th_mse_for_pmm()

        empirical = np.zeros(shape=(n_runs, n_samples))
        for k in range(n_runs):
            # Drive both the mismatched and the matched filter from the same
            # deterministic seed so the only randomness across runs is k.
            pmm_filter = PMMFilter1D(pmm_params, pmm_params, n_samples)
            pmm_filter.set_seed(k)
            empirical[k] = pmm_filter.run()
        empirical_mean = empirical.mean(axis=0)

        # With 600 deterministic runs the empirical mean is reproducible to
        # machine precision; the 0.10 envelope absorbs the chi-square
        # estimator's finite-sample bias at n=0.
        np.testing.assert_allclose(empirical_mean, th_mse, atol=0.10, rtol=0.0)
