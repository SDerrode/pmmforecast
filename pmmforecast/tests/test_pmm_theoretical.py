"""Tests for pmmforecast.analysis.pmm_theoretical."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pmmforecast.analysis.pmm_theoretical import (
    FilterLimitQuadratic,
    TheoreticalMSE,
    _basic_param_summary,
    _collect_spectral_data,
    _compute_filter_quadratic,
    _compute_smoothing_lambda,
    _peak_detection,
    _sigma_equality_flags,
)
from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.models.param_pmm import check_th_pmm_hmm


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

    def test_theoretical_matches_numerical_filtering(self, reference_pmm) -> None:
        """The instantaneous theoretical MSE should match the empirical mean.

        Parametrised over the 5 reference tuples in ``conftest.py`` so a
        regression on any one of them surfaces a precise tuple identifier
        in the test output. Uses a fixed sequence of seeds (0, 1, …,
        n_runs-1) so the test is deterministic across runs and CI matrices:
        a flaky variance-of-the-empirical-mean check could otherwise fall
        outside any tolerance for unlucky seeds. With seeds frozen we can
        pick a tight atol that is still loose enough to absorb the chi-
        square estimator's finite-sample bias at the first index.
        """
        name, pmm_params, _hmm_params = reference_pmm
        n_samples = 5
        # 1500 runs were chosen so the empirical mean has sub-0.05 standard
        # error on every reference tuple at n_samples=5. The previous 600
        # runs were borderline (some tuples landed just outside atol=0.10
        # depending on the B-factor convention used internally).
        n_runs = 1500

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
        # estimator's finite-sample bias at n=0. The error message embeds
        # the reference-tuple name to make a regression easy to triage.
        np.testing.assert_allclose(
            empirical_mean,
            th_mse,
            atol=0.10,
            rtol=0.0,
            err_msg=f"theoretical vs empirical MSE mismatch for tuple {name!r}",
        )


class TestRunOneExperimentHelpers:
    """Cover the helpers extracted from ``run_one_experiment`` in v0.7.0."""

    def test_filter_quadratic_dataclass_fields(self, pmm_params) -> None:
        limit = _compute_filter_quadratic(pmm_params)
        assert isinstance(limit, FilterLimitQuadratic)
        # All scalar floats; l1 and l2 may be NaN on some boundaries but for
        # the canonical fixture both roots are real.
        for attr in ("o", "p", "q", "delta"):
            value = getattr(limit, attr)
            assert isinstance(value, float)
            assert math.isfinite(value)
        assert math.isfinite(limit.l1)
        assert math.isfinite(limit.l2)

    def test_filter_quadratic_satisfies_o_l_squared_pl_q(self, pmm_params) -> None:
        """Check the roots numerically satisfy O*l^2 + P*l + Q = 0."""
        limit = _compute_filter_quadratic(pmm_params)
        for root in (limit.l1, limit.l2):
            residual = limit.o * root**2 + limit.p * root + limit.q
            assert abs(residual) < 1e-9

    def test_smoothing_lambda_recovers_marginal(self, pmm_params) -> None:
        lambda_pmm, det_lambda, smoothing = _compute_smoothing_lambda(pmm_params)
        assert lambda_pmm.shape == (3, 3)
        assert isinstance(det_lambda, float)
        # Sigma_inf should equal Q1 = [[1, b], [b, 1]] for a stable model.
        s_xx, s_xy, s_yy = smoothing
        assert s_xx is not None and abs(s_xx - 1.0) < 1e-9
        assert s_xy is not None and abs(s_xy - pmm_params.get_b()) < 1e-9
        assert s_yy is not None and abs(s_yy - 1.0) < 1e-9

    def test_basic_param_summary_keys(self, pmm_params) -> None:
        summary = _basic_param_summary("pmm", pmm_params)
        for key in (
            "tuple_param_pmm",
            "gamma_pmm",
            "det_gamma_pmm",
            "is_pmm_actually_hmm",
            "a_pmm",
            "det_a_pmm",
            "bbt_pmm",
            "det_bbt_pmm",
        ):
            assert key in summary

    def test_collect_spectral_data_keys(self, pmm_params) -> None:
        spec = _collect_spectral_data("pmm", pmm_params)
        for suffix in ("eigvals_gamma", "eigvecs_gamma", "eigvals_a", "eigvecs_a", "eigvals_bbt", "eigvecs_bbt"):
            assert f"pmm_{suffix}" in spec

    def test_peak_detection_at_boundary(self) -> None:
        # min_index >= n_samples → no prediction region → no peak by definition.
        assert _peak_detection(np.zeros(5), np.zeros(5), 5, 5) == (False, False)
        # Filter-last (n=1, value 0.4) GREATER than predict-first (n=2, value
        # 0.1) → that IS what "peak" means in this code (the filter region
        # ends above the prediction region's first sample).
        pmm_drop = np.array([0.5, 0.4, 0.1, 0.1, 0.1])
        hmm_flat = np.array([0.5, 0.4, 0.4, 0.4, 0.4])
        assert _peak_detection(pmm_drop, hmm_flat, 2, 5) == (True, False)
        # Filter-last <= predict-first → no peak.
        pmm_grow = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        assert _peak_detection(pmm_grow, hmm_flat, 2, 5)[0] is False

    def test_sigma_equality_flags(self) -> None:
        constant = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        flags = _sigma_equality_flags(constant)
        assert flags["sigma1_eq_sigma2"] is True
        assert flags["sigma_12345_equal"] is True
        varying = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
        flags = _sigma_equality_flags(varying)
        assert flags["sigma1_eq_sigma2"] is False
        assert flags["sigma_12345_equal"] is False


class TestMseDiffLinearTime:
    """``compute_instant_mse_diff_vs`` (O(n), augmented covariance) must equal the
    paper-faithful ``compute_gamma`` + ``compute_instant_mse_diff`` path."""

    @staticmethod
    def _reference_diff(pmm, hmm, n: int, split: int) -> np.ndarray:
        th_pmm = TheoreticalMSE(pmm, n, split)
        th_hmm = TheoreticalMSE(hmm, n, split)
        return th_pmm.compute_instant_mse_diff(th_pmm.compute_gamma() - th_hmm.compute_gamma())

    @pytest.mark.parametrize(("n", "split"), [(1, 0), (10, 0), (10, 5), (30, 29), (10, 15), (40, 12)])
    def test_matches_gamma_path_on_reference_models(self, reference_pmm, n: int, split: int) -> None:
        _name, pmm, hmm = reference_pmm
        fast = TheoreticalMSE(pmm, n, split).compute_instant_mse_diff_vs(hmm)
        np.testing.assert_allclose(fast, self._reference_diff(pmm, hmm, n, split), rtol=1e-10, atol=1e-13)

    def test_matches_gamma_path_on_random_models(self) -> None:
        rng = np.random.default_rng(0)
        checked = 0
        while checked < 25:
            pmm, hmm = check_th_pmm_hmm(*rng.uniform(-0.9, 0.9, 5))
            if pmm is None or hmm is None:
                continue
            n = int(rng.integers(2, 35))
            split = int(rng.integers(0, n + 2))
            fast = TheoreticalMSE(pmm, n, split).compute_instant_mse_diff_vs(hmm)
            np.testing.assert_allclose(fast, self._reference_diff(pmm, hmm, n, split), rtol=1e-10, atol=1e-13)
            checked += 1

    def test_excess_mse_is_non_negative(self, reference_pmm) -> None:
        _name, pmm, hmm = reference_pmm
        diff = TheoreticalMSE(pmm, 60, 30).compute_instant_mse_diff_vs(hmm)
        assert np.all(diff >= -1e-12)

    def test_same_model_gives_zero(self, reference_pmm) -> None:
        _name, pmm, _hmm = reference_pmm
        diff = TheoreticalMSE(pmm, 40, 20).compute_instant_mse_diff_vs(pmm)
        np.testing.assert_allclose(diff, 0.0, atol=1e-13)

    def test_long_series_stays_linear_in_memory(self) -> None:
        """At n = 21 600 the dense E[Y_i Y_j] matrix (3.7 GB) must never be built."""
        pmm, hmm = check_th_pmm_hmm(0.9, -0.2, 0.9 * 0.04, 0.9 * -0.2 - 0.2, 0.9 * -0.2 - 0.4)
        assert pmm is not None and hmm is not None
        th = TheoreticalMSE(pmm, 21_600, 10_000)
        mse, mse_s = th.compute_th_mse_for_pmm()
        diff = th.compute_instant_mse_diff_vs(hmm)
        assert th._yy_cache is None
        assert mse.shape == diff.shape == (21_600,)
        assert mse_s.shape == (21_600, 2, 2)
        assert np.all(np.isfinite(diff))
