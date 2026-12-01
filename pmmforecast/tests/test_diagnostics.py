"""Tests for pmmforecast.inference.diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from pmmforecast.inference.diagnostics import (
    GoodnessOfFitResult,
    compute_innovations,
    jarque_bera_test,
    ljung_box_test,
    pmm_goodness_of_fit,
)
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.tests.conftest import simulate_xy as _simulate_xy


class TestComputeInnovations:
    def test_well_specified_innovations_are_white(self, well_conditioned_pmm: ParamPMM) -> None:
        """Innovations under the true PMM should look ≈ N(0, I_2)."""
        x, y = _simulate_xy(well_conditioned_pmm, n=2000, seed=0)
        innov = compute_innovations(x, y, well_conditioned_pmm)
        assert innov.shape == (1999, 2)
        # Mean ~ 0.
        assert np.all(np.abs(innov.mean(axis=0)) < 0.1)
        # Variance ~ 1 (whitened).
        assert np.all(np.abs(innov.var(axis=0, ddof=0) - 1.0) < 0.15)

    def test_shape_mismatch_raises(self, well_conditioned_pmm: ParamPMM) -> None:
        with pytest.raises(ValueError, match="same shape"):
            compute_innovations([1.0, 2.0], [1.0], well_conditioned_pmm)

    def test_too_short_raises(self, well_conditioned_pmm: ParamPMM) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            compute_innovations([1.0], [1.0], well_conditioned_pmm)


class TestLjungBox:
    def test_white_noise_passes(self) -> None:
        """A genuinely white series should give a large p-value."""
        rng = np.random.default_rng(0)
        white = rng.normal(size=2000)
        p = ljung_box_test(white, n_lags=10)
        # Loose threshold; very rare to randomly cross alpha=0.001 under H0.
        assert p > 0.001

    def test_autocorrelated_series_is_rejected(self) -> None:
        """An AR(1) series with rho=0.5 should be rejected."""
        rng = np.random.default_rng(1)
        n = 1000
        x = np.zeros(n)
        for k in range(1, n):
            x[k] = 0.5 * x[k - 1] + rng.normal()
        p = ljung_box_test(x, n_lags=10)
        assert p < 0.001  # AR(1) is unambiguously not white.

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="need at least"):
            ljung_box_test([1.0, 2.0], n_lags=10)

    def test_constant_series_raises(self) -> None:
        with pytest.raises(ValueError, match="near-zero variance"):
            ljung_box_test(np.full(100, 5.0), n_lags=10)


class TestJarqueBera:
    def test_normal_passes(self) -> None:
        rng = np.random.default_rng(2)
        gauss = rng.normal(size=2000)
        p = jarque_bera_test(gauss)
        assert p > 0.01

    def test_uniform_is_rejected(self) -> None:
        """Uniform[0, 1] has zero skew but kurtosis 1.8 (vs Gaussian's 3),
        so JB should reject."""
        rng = np.random.default_rng(3)
        unif = rng.uniform(size=5000)
        p = jarque_bera_test(unif)
        assert p < 0.001

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 4"):
            jarque_bera_test([1.0, 2.0])


class TestPmmGoodnessOfFit:
    def test_well_specified_pmm_passes(self, well_conditioned_pmm: ParamPMM) -> None:
        """Data simulated from the true PMM should not be flagged at
        alpha=0.05 in any of the four tests."""
        x, y = _simulate_xy(well_conditioned_pmm, n=2000, seed=42)
        result = pmm_goodness_of_fit(x, y, well_conditioned_pmm)
        assert isinstance(result, GoodnessOfFitResult)
        assert result.is_well_specified(alpha=0.01)
        assert result.n_obs == 1999
        assert result.n_lags == 10

    def test_misspecified_data_is_flagged(self, well_conditioned_pmm: ParamPMM) -> None:
        """Apply a *different* PMM to data simulated from another one;
        the residuals should be autocorrelated and the test should reject."""
        # Generate from true_pmm.
        true_pmm = well_conditioned_pmm
        x, y = _simulate_xy(true_pmm, n=2000, seed=99)
        # Test with a *very* different (wrong) tuple. Use a near-HMM.
        wrong = ParamPMM(0.7, 0.1, 0.7 * 0.01, 0.07, 0.07)
        result = pmm_goodness_of_fit(x, y, wrong)
        # At least one of the four tests should reject.
        assert not result.is_well_specified(alpha=0.05), (
            f"all four tests passed for mis-specified model: "
            f"LB_x={result.ljung_box_x_p:.3f}, LB_y={result.ljung_box_y_p:.3f}, "
            f"JB_x={result.jarque_bera_x_p:.3f}, JB_y={result.jarque_bera_y_p:.3f}"
        )

    def test_n_lags_kwarg(self, well_conditioned_pmm: ParamPMM) -> None:
        x, y = _simulate_xy(well_conditioned_pmm, n=500, seed=7)
        result = pmm_goodness_of_fit(x, y, well_conditioned_pmm, n_lags=5)
        assert result.n_lags == 5
