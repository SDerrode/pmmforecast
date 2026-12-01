"""Tests for pmmforecast.inference.pmm_predictor."""

from __future__ import annotations

import numpy as np

from pmmforecast.inference.pmm_predictor import PMMPredictor1D, check_num_pmm_hmm, run_one_experiment


class TestPredictor:
    def test_predictor_seed_reproducibility(self, pmm_params) -> None:
        a = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples=20, start_predict_index=10)
        a.set_seed(11)
        result_a = a.run(exp_id=0)

        b = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples=20, start_predict_index=10)
        b.set_seed(11)
        result_b = b.run(exp_id=0)

        assert result_a[0] == result_b[0]
        np.testing.assert_array_equal(result_a[1], result_b[1])
        np.testing.assert_array_equal(result_a[2], result_b[2])

    def test_predictor_filter_only_when_split_at_end(self, pmm_params) -> None:
        # start_predict_index >= n_samples - 1 → no actual forecasting step.
        n = 15
        pred = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples=n, start_predict_index=n)
        pred.set_seed(3)
        mse_predict, mse_x, _ = pred.run(exp_id=0)
        # No prediction region to average → mse_predict is NaN.
        assert np.isnan(mse_predict)
        assert mse_x.shape == (n,)

    def test_predictor_pmm_better_than_hmm_on_pmm_data(self, pmm_params, hmm_params) -> None:
        n_runs = 40
        n_samples = 200
        pmm_predict_mses: list[float] = []
        hmm_predict_mses: list[float] = []

        for _ in range(n_runs):
            result = run_one_experiment(
                pmm_params,
                hmm_params,
                n_samples=n_samples,
                start_predict_index=80,
            )
            pmm_predict_mses.append(result[0])
            hmm_predict_mses.append(result[3])

        # Average prediction MSE under the right model is lower.
        assert np.mean(pmm_predict_mses) < np.mean(hmm_predict_mses)


class TestCheckNumPmmHmm:
    def test_valid_tuple_passes(self, pmm_params, hmm_params) -> None:
        assert check_num_pmm_hmm(pmm_params, hmm_params) is True


class TestPredictionIntervalCoverage:
    """Empirical coverage of the predictor's 95 % credible interval.

    Under a well-specified PMM, ``[E[X_{n+k} | Y_1^n] ± z * sqrt(Var[X_{n+k} | Y_1^n])]``
    with ``z = 1.96`` should cover the true ``X_{n+k}`` at 95 %. This is
    the predictive analogue of ``test_theoretical_matches_numerical_filtering``
    on the MSE — the same recursions, but tested on the *uncertainty
    quantification* instead of the point estimate.

    Sample-size sensitivity : for K trajectories, the empirical coverage
    rate has Bernoulli standard error ``sqrt(0.95 * 0.05 / K)``. With
    ``K = 500`` the 2-sigma envelope is roughly ``[0.93, 0.97]``, so
    we use ``[0.92, 0.98]`` as the test tolerance to absorb both that
    sampling noise and the chi² estimator's finite-sample bias.
    """

    def test_95pct_credible_interval_covers_at_95pct(self, pmm_params) -> None:
        """Frequentist coverage of the 95 % CI under correct model."""
        n_samples = 80
        start_predict_index = 40
        n_runs = 500
        z = 1.96  # standard normal quantile for 95 % two-sided

        # Aggregate counts of in-CI events across all (run, prediction-step) pairs.
        n_inside = 0
        n_total = 0
        for k in range(n_runs):
            pred = PMMPredictor1D(
                pmm_params,
                pmm_params,
                pmm_params,
                n_samples=n_samples,
                start_predict_index=start_predict_index,
            )
            pred.set_seed(k)
            tab = np.array(list(pred.predict_generator()))
            # Slice the prediction region only (rows after start_predict_index).
            x_true = tab[start_predict_index + 1 :, 0]
            e_pred = tab[start_predict_index + 1 :, 2]
            var_xx = tab[start_predict_index + 1 :, 3]
            sigma = np.sqrt(var_xx)

            inside = np.abs(x_true - e_pred) <= z * sigma
            n_inside += int(np.sum(inside))
            n_total += inside.size

        coverage = n_inside / n_total
        assert 0.92 <= coverage <= 0.98, (
            f"empirical coverage of the 95 % prediction CI = {coverage:.3f}; "
            f"expected ~0.95 (target window [0.92, 0.98])"
        )


class TestYForecast:
    """The Y forecast column and ``mse_y`` (0.22.1: ``mse_y`` was computed from Cov[X, Y])."""

    def test_mse_y_is_the_squared_y_forecast_error(self, pmm_params) -> None:
        n_samples, split = 60, 30
        pred = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples=n_samples, start_predict_index=split)
        pred.set_seed(5)
        tab = np.array(list(pred.predict_generator()))
        assert tab.shape == (n_samples, 7)
        # Up to the split the Y "estimate" is the observation itself.
        np.testing.assert_array_equal(tab[: split + 1, 6], tab[: split + 1, 1])

        pred.set_seed(5)
        _, _, mse_y = pred.run(exp_id=0)
        np.testing.assert_array_equal(mse_y[: split + 1], 0.0)
        np.testing.assert_allclose(mse_y[split + 1 :], (tab[split + 1 :, 6] - tab[split + 1 :, 1]) ** 2)
        assert not np.allclose(mse_y[split + 1 :], (tab[split + 1 :, 4] - tab[split + 1 :, 1]) ** 2)

    def test_y_forecast_is_a_power_of_a_applied_to_the_split_state(self, pmm_params) -> None:
        n_samples, split = 40, 20
        pred = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples=n_samples, start_predict_index=split)
        pred.set_seed(9)
        tab = np.array(list(pred.predict_generator()))
        z_split = np.array([tab[split, 2], tab[split, 1]])
        a = pmm_params.get_a_matrix()
        a_k = np.eye(2)
        for k in range(1, n_samples - split):
            a_k = a_k @ a
            np.testing.assert_allclose(tab[split + k, [2, 6]], a_k @ z_split, rtol=1e-12, atol=1e-12)

    def test_95pct_y_prediction_interval_covers_at_95pct(self, pmm_params) -> None:
        """Frequentist coverage of ``E[Y_{n+k}|Y_1^n] ± 1.96 sqrt(Var[Y_{n+k}|Y_1^n])`` under the true model."""
        n_samples, split, n_runs, z = 80, 40, 500, 1.96
        n_inside = n_total = 0
        for k in range(n_runs):
            pred = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples=n_samples, start_predict_index=split)
            pred.set_seed(k)
            tab = np.array(list(pred.predict_generator()))
            inside = np.abs(tab[split + 1 :, 1] - tab[split + 1 :, 6]) <= z * np.sqrt(tab[split + 1 :, 5])
            n_inside += int(inside.sum())
            n_total += inside.size
        coverage = n_inside / n_total
        assert 0.92 <= coverage <= 0.98, f"empirical coverage of the 95 % Y prediction interval = {coverage:.3f}"
