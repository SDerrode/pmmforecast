"""Tests for pmmforecast.inference.estimation."""

from __future__ import annotations

import numpy as np
import pytest

from pmmforecast.inference.estimation import (
    aic_bic,
    compute_standard_errors,
    confidence_intervals,
    empirical_moments,
    estimate_pmm_from_moments,
    estimate_pmm_mle,
    estimate_pmm_mle_y_only,
    neg_log_likelihood_xy,
    neg_log_likelihood_y_only,
    standardise,
)
from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.tests.conftest import simulate_xy as _simulate_xy
from pmmforecast.utils.exceptions import ParamPMMError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TestStandardise:
    def test_returns_zero_mean_unit_variance(self) -> None:
        rng = np.random.default_rng(0)
        arr = rng.normal(loc=3.5, scale=2.1, size=500)
        out = standardise(arr)
        assert abs(out.mean()) < 1e-12
        assert abs(out.std(ddof=0) - 1.0) < 1e-12

    def test_constant_series_raises(self) -> None:
        with pytest.raises(ValueError, match="near-zero variance"):
            standardise(np.full(10, 4.2))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_raises(self, bad: float) -> None:
        arr = np.random.default_rng(0).normal(size=50)
        arr[7] = bad
        with pytest.raises(ValueError, match="missing or non-finite"):
            standardise(arr)

    def test_allow_missing_keeps_nan_and_standardises_observed(self) -> None:
        arr = np.random.default_rng(0).normal(loc=2.0, scale=3.0, size=200)
        arr[[3, 50, 51, 199]] = np.nan
        out = standardise(arr, allow_missing=True)
        assert np.array_equal(np.isnan(out), np.isnan(arr))
        assert abs(np.nanmean(out)) < 1e-12
        assert abs(np.nanstd(out) - 1.0) < 1e-12

    def test_allow_missing_still_rejects_inf(self) -> None:
        arr = np.random.default_rng(0).normal(size=20)
        arr[2] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            standardise(arr, allow_missing=True)


class TestEmpiricalMoments:
    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same shape"):
            empirical_moments([1, 2, 3], [1, 2])

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            empirical_moments([0.5], [0.3])

    def test_two_d_raises(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            empirical_moments(np.zeros((4, 2)), np.zeros((4, 2)))


# ---------------------------------------------------------------------------
# Moments estimator
# ---------------------------------------------------------------------------


class TestEstimatePmmFromMoments:
    def test_recovers_simulated_pmm(self, well_conditioned_pmm: ParamPMM) -> None:
        """On a long simulated PMM trajectory the estimator must return a
        tuple within ~0.05 of the truth (chi² standard error ~ 1/√n).
        Uses ``well_conditioned_pmm`` rather than the default fixture
        whose slow mixing would need n > 100k for this tolerance."""
        x, y = _simulate_xy(well_conditioned_pmm, n=10_000, seed=42)
        recovered = estimate_pmm_from_moments(x, y)
        for true_v, rec_v, name in zip(
            well_conditioned_pmm.get_abcde(),
            recovered.get_abcde(),
            "abcde",
            strict=True,
        ):
            assert abs(true_v - rec_v) < 0.05, f"param {name}: expected ~{true_v:.4f}, got {rec_v:.4f}"

    def test_recovers_strict_hmm(self) -> None:
        """An HMM is just a constrained PMM: the estimator must still recover
        a tuple consistent with c=ab², d=e=ab on simulated HMM data."""
        a, b = 0.7, 0.3
        hmm = ParamPMM(a, b, a * b * b, a * b, a * b)
        x, y = _simulate_xy(hmm, n=10_000, seed=7)
        recovered = estimate_pmm_from_moments(x, y)
        a_h, b_h, c_h, d_h, e_h = recovered.get_abcde()
        # Empirical noise ~0.02 on each lag-1 covariance for n=10k.
        assert abs(a_h - a) < 0.05
        assert abs(b_h - b) < 0.05
        assert abs(c_h - a * b * b) < 0.05
        assert abs(d_h - a * b) < 0.05
        assert abs(e_h - a * b) < 0.05

    def test_propagates_constructor_error(self, monkeypatch) -> None:
        """When empirical moments fall outside the PMM-valid region, the
        estimator must surface ParamPMMError with the offending tuple in
        the message. We use ``monkeypatch`` to inject a known-bad tuple
        rather than engineering pathological input data — short series
        that *almost* trip the algebraic boundary now go through the
        more lenient Cholesky factorisation path (v0.15.0 numerical
        nits) without raising."""
        from pmmforecast.classes import estimation as est

        # Force the moments to a known-non-PD tuple. (0.99, 0.5, 0.99, 0.99, 0.99)
        # has det(Gamma) < 0 — confirmed by direct ParamPMM construction.
        monkeypatch.setattr(
            est,
            "empirical_moments",
            lambda _x, _y: (0.99, 0.5, 0.99, 0.99, 0.99),
        )

        x = np.linspace(0.0, 1.0, 50)
        y = np.linspace(0.0, 1.0, 50)
        with pytest.raises(ParamPMMError, match="non-PD"):
            estimate_pmm_from_moments(x, y)


# ---------------------------------------------------------------------------
# MLE estimator (experimental)
# ---------------------------------------------------------------------------


class TestEstimatePmmMle:
    def test_recovers_simulated_pmm(self, well_conditioned_pmm: ParamPMM) -> None:
        """MLE should match the truth at least as well as the moment
        estimator for moderate n. Loose 0.10 envelope to accommodate the
        Nelder-Mead simplex precision."""
        x, y = _simulate_xy(well_conditioned_pmm, n=2000, seed=1)
        recovered, result = estimate_pmm_mle(x, y)
        assert result.success or result.fun < 1e6
        for true_v, rec_v, name in zip(
            well_conditioned_pmm.get_abcde(),
            recovered.get_abcde(),
            "abcde",
            strict=True,
        ):
            assert abs(true_v - rec_v) < 0.10, f"param {name}: expected ~{true_v:.4f}, got {rec_v:.4f}"

    def test_uses_initial_guess(self, well_conditioned_pmm: ParamPMM) -> None:
        """Starting from the true tuple, the optimiser must not drift
        far away (good likelihood at the start point)."""
        x, y = _simulate_xy(well_conditioned_pmm, n=500, seed=2)
        recovered, _ = estimate_pmm_mle(x, y, x0=well_conditioned_pmm.get_abcde())
        for true_v, rec_v in zip(
            well_conditioned_pmm.get_abcde(),
            recovered.get_abcde(),
            strict=True,
        ):
            assert abs(true_v - rec_v) < 0.15

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 5"):
            estimate_pmm_mle([0.1, 0.2], [0.3, 0.4])


# ---------------------------------------------------------------------------
# Y-only MLE (Kalman likelihood)
# ---------------------------------------------------------------------------


class TestEstimatePmmMleYOnly:
    def test_recovers_marginal_y_distribution(self, well_conditioned_pmm: ParamPMM) -> None:
        """Y-only MLE may not recover the original tuple (identifiability),
        but the *marginal* Y autocovariance should match. Check that the
        first lag-1 autocorrelation of Y predicted by the recovered PMM
        is close to the empirical one."""
        _x, y = _simulate_xy(well_conditioned_pmm, n=3000, seed=11)
        recovered, _result = estimate_pmm_mle_y_only(y)
        # The recovered tuple's c parameter is the lag-1 autocorrelation of Y.
        empirical_lag1_y = float(np.corrcoef(y[:-1], y[1:])[0, 1])
        recov_c = recovered.get_c()
        assert abs(recov_c - empirical_lag1_y) < 0.05, (
            f"recovered c={recov_c:.3f} should match empirical lag-1 y={empirical_lag1_y:.3f}"
        )

    def test_sign_convention_b_positive(self, well_conditioned_pmm: ParamPMM) -> None:
        """The Y-only MLE post-processes to enforce b >= 0."""
        _x, y = _simulate_xy(well_conditioned_pmm, n=500, seed=3)
        recovered, _ = estimate_pmm_mle_y_only(y)
        assert recovered.get_b() >= -1e-6  # numerical tolerance.

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 5"):
            estimate_pmm_mle_y_only([0.1, 0.2])

    def test_two_d_raises(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            estimate_pmm_mle_y_only(np.zeros((4, 2)))

    def test_constant_y_raises(self) -> None:
        with pytest.raises(ValueError, match="near-zero variance"):
            estimate_pmm_mle_y_only(np.full(50, 2.0))

    def test_invalid_n_restarts_raises(self, well_conditioned_pmm: ParamPMM) -> None:
        _x, y = _simulate_xy(well_conditioned_pmm, n=200, seed=0)
        with pytest.raises(ValueError, match="n_restarts must be at least 1"):
            estimate_pmm_mle_y_only(y, n_restarts=0)

    def test_n_restarts_finds_better_or_equal_optimum(
        self,
        well_conditioned_pmm: ParamPMM,
    ) -> None:
        """Multi-start should never make things worse: the best NLL
        across N restarts is ≤ the NLL of a single start. The default
        x0 may already land in the global minimum, so equality is fine
        — but the random restarts must not strictly worsen the result."""
        _x, y = _simulate_xy(well_conditioned_pmm, n=300, seed=1)
        _, single = estimate_pmm_mle_y_only(y, n_restarts=1, seed=42)
        _, multi = estimate_pmm_mle_y_only(y, n_restarts=4, seed=42)
        assert float(multi.fun) <= float(single.fun) + 1e-8


# ---------------------------------------------------------------------------
# Information criteria
# ---------------------------------------------------------------------------


class TestAicBic:
    def test_formulas(self) -> None:
        """Spot-check the textbook formulas: AIC = 2k - 2 log L,
        BIC = k log N - 2 log L."""
        log_l = -42.0
        n_params = 5
        n_obs = 100
        aic, bic = aic_bic(log_l, n_params, n_obs)
        assert aic == 2 * 5 - 2 * (-42.0)  # 94
        assert abs(bic - (5 * np.log(100) - 2 * (-42.0))) < 1e-12

    def test_aic_lower_for_simpler_model_at_equal_loglik(self) -> None:
        """At equal log-likelihood, AIC prefers fewer parameters."""
        aic_pmm, _ = aic_bic(-50.0, n_params=5, n_obs=200)
        aic_hmm, _ = aic_bic(-50.0, n_params=2, n_obs=200)
        assert aic_hmm < aic_pmm

    def test_bic_penalises_more_with_n(self) -> None:
        """BIC's complexity penalty grows like log(n_obs)."""
        _, bic_small = aic_bic(-50.0, n_params=5, n_obs=10)
        _, bic_large = aic_bic(-50.0, n_params=5, n_obs=10_000)
        assert bic_large > bic_small

    def test_invalid_n_obs_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            aic_bic(-1.0, n_params=5, n_obs=0)

    def test_invalid_n_params_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            aic_bic(-1.0, n_params=-1, n_obs=10)


# ---------------------------------------------------------------------------
# Standard errors / confidence intervals on MLE
# ---------------------------------------------------------------------------


class TestStandardErrors:
    def test_se_finite_and_positive_at_mle(self, well_conditioned_pmm: ParamPMM) -> None:
        """At a well-conditioned MLE point, the Hessian is PD and standard
        errors are finite and positive on every parameter."""
        x, y = _simulate_xy(well_conditioned_pmm, n=2000, seed=1)
        x_std = standardise(x)
        y_std = standardise(y)

        recovered, _ = estimate_pmm_mle(x, y)
        se, cov = compute_standard_errors(
            neg_log_likelihood_xy,
            np.asarray(recovered.get_abcde()),
            (x_std, y_std),
        )
        assert se.shape == (5,)
        assert cov.shape == (5, 5)
        assert np.all(np.isfinite(se))
        assert np.all(se > 0)
        # Covariance is symmetric.
        np.testing.assert_allclose(cov, cov.T, atol=1e-9, rtol=0.0)

    def test_se_shrinks_with_sample_size(self, well_conditioned_pmm: ParamPMM) -> None:
        """SE should scale roughly as 1/sqrt(n) — double n, expect SE
        to drop by ~sqrt(2) ≈ 1.414."""
        true_tup = np.asarray(well_conditioned_pmm.get_abcde())

        x_short, y_short = _simulate_xy(well_conditioned_pmm, n=1000, seed=42)
        x_long, y_long = _simulate_xy(well_conditioned_pmm, n=4000, seed=42)

        se_short, _ = compute_standard_errors(
            neg_log_likelihood_xy,
            true_tup,
            (standardise(x_short), standardise(y_short)),
        )
        se_long, _ = compute_standard_errors(
            neg_log_likelihood_xy,
            true_tup,
            (standardise(x_long), standardise(y_long)),
        )
        # Ratio should be roughly sqrt(4000/1000) = 2 ; allow a wide tolerance
        # because numerical Hessian noise is non-negligible.
        ratios = se_short / se_long
        assert np.all(ratios > 1.3), f"SE didn't shrink enough: ratios={ratios}"
        assert np.all(ratios < 4.0), f"SE shrunk too much: ratios={ratios}"


class TestConfidenceIntervals:
    def test_format_and_ordering(self) -> None:
        """CIs are 2-column with lower < upper for each row."""
        params = np.array([0.5, 0.3, 0.1, 0.4, 0.2])
        se = np.array([0.05, 0.04, 0.03, 0.06, 0.04])
        ci = confidence_intervals(params, se, alpha=0.05)
        assert ci.shape == (5, 2)
        # All lower < upper.
        assert np.all(ci[:, 0] < ci[:, 1])
        # Symmetric: midpoint == params.
        np.testing.assert_allclose((ci[:, 0] + ci[:, 1]) / 2, params)

    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha must be in"):
            confidence_intervals([0.5], [0.05], alpha=0.0)
        with pytest.raises(ValueError, match="alpha must be in"):
            confidence_intervals([0.5], [0.05], alpha=1.0)

    def test_alpha_widens_ci(self) -> None:
        """Smaller alpha (e.g. 99% CI) gives wider intervals."""
        params = np.array([0.5])
        se = np.array([0.05])
        ci_95 = confidence_intervals(params, se, alpha=0.05)
        ci_99 = confidence_intervals(params, se, alpha=0.01)
        width_95 = ci_95[0, 1] - ci_95[0, 0]
        width_99 = ci_99[0, 1] - ci_99[0, 0]
        assert width_99 > width_95

    def test_recovers_truth_at_mle(self, well_conditioned_pmm: ParamPMM) -> None:
        """The 95% CI on each parameter should contain the true value
        when the data is generated from that PMM (in expectation, not
        every single time)."""
        x, y = _simulate_xy(well_conditioned_pmm, n=3000, seed=10)
        recovered, _ = estimate_pmm_mle(x, y)
        recov_tup = np.asarray(recovered.get_abcde())
        true_tup = np.asarray(well_conditioned_pmm.get_abcde())

        se, _ = compute_standard_errors(
            neg_log_likelihood_xy,
            recov_tup,
            (standardise(x), standardise(y)),
        )
        ci = confidence_intervals(recov_tup, se, alpha=0.05)

        # At least 4/5 parameters should have their truth inside the 95% CI
        # (with single-test margin for the chi^2 estimator's bias).
        n_covered = int(np.sum((ci[:, 0] <= true_tup) & (true_tup <= ci[:, 1])))
        assert n_covered >= 4, (
            f"only {n_covered}/5 parameters covered by 95% CI: "
            f"true={true_tup}, recovered={recov_tup}, ci_lo={ci[:, 0]}, ci_hi={ci[:, 1]}"
        )


# ---------------------------------------------------------------------------
# Y-only MLE: missing data, starting points, identifiability, AR(1) oracle
# ---------------------------------------------------------------------------


def _y_series(params: ParamPMM, n: int, seed: int) -> np.ndarray:
    return standardise(_simulate_xy(params, n=n, seed=seed)[1])


def _ar1_nll(c: float, y: np.ndarray) -> float:
    """Closed-form NLL of a standardised Gaussian AR(1) with coefficient ``c``."""
    v = 1.0 - c * c
    first = 0.5 * (y[0] ** 2 + np.log(2.0 * np.pi))
    rest = 0.5 * ((y[1:] - c * y[:-1]) ** 2 / v + np.log(2.0 * np.pi * v))
    return float(first + rest.sum())


def _invariants(t: tuple[float, ...]) -> tuple[float, float, float]:
    a, b, c, d, e = t
    return c, (a + c - b * (d + e)) / (1 - b * b), (a * c - d * e) / (1 - b * b)


class TestYOnlyMissingData:
    """NaN marks a missing value for the Y-only likelihood and estimator."""

    @staticmethod
    def _with_gaps(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
        out = y.copy()
        out[np.random.default_rng(seed).random(y.size) < frac] = np.nan
        return out

    def test_nll_with_nan_equals_filter_state_nll(self) -> None:
        tup = (0.5, 0.3, 0.6, 0.2, 0.4)
        y = self._with_gaps(_y_series(ParamPMM(*tup), n=400, seed=4), 0.2, 4)
        expected = PMMFilter1D(None, ParamPMM(*tup), y.size).filter_state(y).nll
        assert neg_log_likelihood_y_only(np.array(tup), y) == pytest.approx(expected, rel=1e-13)

    def test_nll_rejects_inf(self) -> None:
        y = np.random.default_rng(1).normal(size=100)
        y[3] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            neg_log_likelihood_y_only(np.array([0.0, 0.0, 0.5, 0.0, 0.0]), y)

    def test_estimator_rejects_all_but_four_missing(self) -> None:
        y = np.full(50, np.nan)
        y[[1, 7, 20, 33]] = [0.1, -0.4, 0.3, 0.9]
        with pytest.raises(ValueError, match="at least 5 observed"):
            estimate_pmm_mle_y_only(y)

    def test_estimator_rejects_inf(self) -> None:
        y = np.random.default_rng(1).normal(size=100)
        y[10] = -np.inf
        with pytest.raises(ValueError, match="infinite"):
            estimate_pmm_mle_y_only(y)

    def test_estimator_with_gaps_is_a_valid_mle(self) -> None:
        """With 15 % missing values the fit must reach at least the likelihood of
        the true tuple, and recover ``c`` (the lag-1 autocorrelation of Y)."""
        truth = (0.5, 0.3, 0.6, 0.2, 0.4)
        y_gaps = self._with_gaps(_simulate_xy(ParamPMM(*truth), n=3000, seed=11)[1], 0.15, 11)
        params, result = estimate_pmm_mle_y_only(y_gaps)
        y_std = standardise(y_gaps, allow_missing=True)
        assert result.fun <= neg_log_likelihood_y_only(np.array(truth), y_std) + 1e-6
        assert abs(params.get_c() - truth[2]) < 0.05

    def test_joint_estimators_still_reject_nan(self) -> None:
        x = np.random.default_rng(0).normal(size=100)
        y = np.random.default_rng(1).normal(size=100)
        y[5] = np.nan
        with pytest.raises(ValueError, match="needs complete data"):
            estimate_pmm_from_moments(x, y)

    def test_diagnostics_reject_nan(self, well_conditioned_pmm: ParamPMM) -> None:
        from pmmforecast.inference.diagnostics import compute_innovations

        x = np.random.default_rng(0).normal(size=100)
        y = np.random.default_rng(1).normal(size=100)
        y[5] = np.nan
        with pytest.raises(ValueError, match="need complete data"):
            compute_innovations(x, y, well_conditioned_pmm)


class TestYOnlyStartingPoints:
    def test_persistent_series_not_worse_than_ar1_submodel(self) -> None:
        """On a persistent series the fit must reach at least the AR(1) sub-model."""
        truth = ParamPMM(0.0, 0.0, 0.99, 0.0, 0.0)
        y = _y_series(truth, n=600, seed=7)
        r = float(np.clip(np.mean(y[1:] * y[:-1]), -0.999, 0.999))
        _params, result = estimate_pmm_mle_y_only(y)
        assert result.fun <= neg_log_likelihood_y_only(np.array([0.0, 0.0, r, 0.0, 0.0]), y) + 1e-6

    def test_explicit_x0_is_deterministic(self) -> None:
        """With an explicit ``x0`` the fit is deterministic (no extra AR(1) start)."""
        y = _y_series(ParamPMM(0.5, 0.3, 0.6, 0.2, 0.4), n=200, seed=2)
        x0 = (0.5, 0.3, 0.1, 0.4, 0.2)
        _, res_a = estimate_pmm_mle_y_only(y, x0=x0)
        _, res_b = estimate_pmm_mle_y_only(y, x0=x0)
        assert res_a.fun == res_b.fun


class TestYOnlyEquivalenceClass:
    """The law of Y depends on the tuple only through (c, tr A, det A)."""

    @staticmethod
    def _same_class(base: tuple[float, ...], b2: float, s: float) -> tuple[float, ...]:
        c, tr_a, det_a = _invariants(base)
        a = tr_a * (1 - b2 * b2) - c + b2 * s
        p = a * c - det_a * (1 - b2 * b2)
        root = np.sqrt(s * s - 4 * p)
        return (a, b2, c, (s + root) / 2, (s - root) / 2)

    @pytest.mark.parametrize(("b2", "s"), [(0.5, 0.3), (0.7, 0.6), (0.1, 0.6), (0.0, 0.6)])
    def test_same_invariants_same_nll(self, b2: float, s: float) -> None:
        base = (0.5, 0.3, 0.6, 0.2, 0.4)
        other = self._same_class(base, b2, s)
        assert np.allclose(_invariants(other), _invariants(base))
        y = _y_series(ParamPMM(*base), n=300, seed=3)
        ParamPMM(*other)  # must be constructible
        nll_base = neg_log_likelihood_y_only(np.array(base), y)
        nll_other = neg_log_likelihood_y_only(np.array(other), y)
        assert abs(nll_base - nll_other) < 1e-8 * max(abs(nll_base), 1.0)

    def test_swap_d_e_is_in_the_class(self) -> None:
        base = (0.5, 0.3, 0.6, 0.2, 0.4)
        y = _y_series(ParamPMM(*base), n=300, seed=3)
        swapped = (0.5, 0.3, 0.6, 0.4, 0.2)
        nll_a = neg_log_likelihood_y_only(np.array(base), y)
        nll_b = neg_log_likelihood_y_only(np.array(swapped), y)
        assert abs(nll_a - nll_b) < 1e-8 * max(abs(nll_a), 1.0)


class TestYOnlyAR1Oracle:
    """Y is AR(1) iff (d - b c)(e - b c) = 0 ; the Y-only NLL then equals the
    closed-form AR(1) likelihood with coefficient c."""

    @pytest.mark.parametrize(
        "tup",
        [
            (0.8, 0.5, 0.7, 0.35, 0.6),  # d = b c
            (0.8, 0.5, 0.7, 0.6, 0.35),  # e = b c
            (0.0, 0.0, 0.7, 0.0, 0.0),  # b = 0, d = e = 0
        ],
    )
    def test_nll_matches_closed_form_ar1(self, tup: tuple[float, ...]) -> None:
        _a, b, c, d, e = tup
        assert (d - b * c) * (e - b * c) == pytest.approx(0.0, abs=1e-12)
        rng = np.random.default_rng(5)
        y = standardise(rng.normal(size=400))
        assert neg_log_likelihood_y_only(np.array(tup), y) == pytest.approx(_ar1_nll(c, y), abs=1e-9)


class TestYOnlyNllMatchesStepwiseFilter:
    """The vectorised Y-only NLL must equal the step-by-step ``PMMFilter1D`` one."""

    @staticmethod
    def _reference_nll(tup: tuple[float, ...], y: np.ndarray) -> float:
        params = ParamPMM(*tup)
        e_filter, _, s_arr = PMMFilter1D(None, params, y.size).filter_observations(y)
        a3, a4 = params.get_alpha_3(), params.get_alpha_4()
        nll = 0.5 * (float(y[0]) ** 2 + np.log(2.0 * np.pi))
        for k in range(1, y.size):
            s_yy = float(s_arr[k][1, 1])
            resid = float(y[k] - (a3 * e_filter[k - 1] + a4 * y[k - 1]))
            nll += 0.5 * (resid * resid / s_yy + np.log(2.0 * np.pi * s_yy))
        return float(nll)

    @pytest.mark.parametrize("n", [5, 30, 400, 3000])
    @pytest.mark.parametrize(
        "tup",
        [
            (0.5, 0.3, 0.6, 0.2, 0.4),
            (0.8, 0.5, 0.7, 0.35, 0.6),
            (0.0, 0.0, 0.99, 0.0, 0.0),  # persistent: slow variance convergence
            (0.5, 0.3, -0.9, -0.27, -0.27),
        ],
    )
    def test_matches_reference(self, tup: tuple[float, ...], n: int) -> None:
        y = standardise(np.random.default_rng(n).normal(size=n))
        fast = neg_log_likelihood_y_only(np.array(tup), y)
        ref = self._reference_nll(tup, y)
        assert abs(fast - ref) < 1e-10 * max(abs(ref), 1.0)

    def test_non_constructible_tuple_is_infinite(self) -> None:
        y = standardise(np.random.default_rng(0).normal(size=50))
        assert neg_log_likelihood_y_only(np.array([2.0, 2.0, 2.0, 2.0, 2.0]), y) == np.inf

    def test_long_series_is_fast(self) -> None:
        """Guards against a regression to the per-step Python loop (0.26 s at n = 21 600)."""
        import time

        y = standardise(np.random.default_rng(1).normal(size=21_600))
        tup = np.array([0.5, 0.3, 0.6, 0.2, 0.4])
        neg_log_likelihood_y_only(tup, y)  # warm-up
        start = time.perf_counter()
        for _ in range(5):
            neg_log_likelihood_y_only(tup, y)
        assert (time.perf_counter() - start) / 5 < 0.05
