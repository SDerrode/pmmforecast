"""Tests for prg.classes.pmm_theoretical."""

from __future__ import annotations

import numpy as np

from prg.classes.pmm_filter import run_one_experiment as run_filter_experiment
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

        Use a small filtering window to keep the variance of the empirical
        estimate low, average over many runs, then check element-wise
        agreement within a generous tolerance.
        """
        n_samples = 5
        n_runs = 600

        th = TheoreticalMSE(pmm_params, n_samples=n_samples, start_predict_index=n_samples)
        th_mse, _ = th.compute_th_mse_for_pmm()

        empirical = np.zeros(shape=(n_runs, n_samples))
        for k in range(n_runs):
            pmm_mse, _ = run_filter_experiment(pmm_params, hmm_params, n_samples)
            empirical[k] = pmm_mse
        empirical_mean = empirical.mean(axis=0)

        # Tolerance picked for n_runs=600 Monte-Carlo noise on a chi-square-
        # distributed estimator: the variance of the empirical mean of
        # X^2 over 600 samples is roughly 2*Var[X]^2/n_runs ≈ 0.003, giving a
        # 4-sigma envelope of ~0.22. The first index (n=0) is essentially
        # Var[X_0|Y_0] = 1 - b^2 and has the highest variance.
        np.testing.assert_allclose(empirical_mean, th_mse, atol=0.15, rtol=0.0)
