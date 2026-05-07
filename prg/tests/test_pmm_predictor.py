"""Tests for prg.inference.pmm_predictor."""

from __future__ import annotations

import numpy as np

from prg.inference.pmm_predictor import PMMPredictor1D, check_num_pmm_hmm, run_one_experiment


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
