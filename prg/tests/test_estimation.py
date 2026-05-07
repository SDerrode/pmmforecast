"""Tests for prg.classes.estimation."""

from __future__ import annotations

import numpy as np
import pytest

from prg.classes.estimation import (
    _empirical_moments,
    _standardise,
    estimate_pmm_from_moments,
    estimate_pmm_mle,
    estimate_pmm_mle_y_only,
)
from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_simulator import PMMSimulator1D
from prg.utils.exceptions import ParamPMMError


def _simulate_xy(params: ParamPMM, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    sim = PMMSimulator1D(params, n_samples=n)
    sim.set_seed(seed)
    traj = np.array(list(sim.simulate_generator()))
    return traj[:, 0], traj[:, 1]


# A well-conditioned PMM (rho(A) ~ 0.52, det(BBt) ~ 0.62). The default
# ``pmm_params`` fixture is the showcase tuple with rho(A) ~ 0.995, whose
# slow mixing means 10k samples are not enough for the 1/sqrt(n) chi^2
# error to drop below 0.05 — see audit Section 5 V1.
@pytest.fixture
def well_conditioned_pmm() -> ParamPMM:
    return ParamPMM(0.5, 0.3, 0.1, 0.4, 0.2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TestStandardise:
    def test_returns_zero_mean_unit_variance(self) -> None:
        rng = np.random.default_rng(0)
        arr = rng.normal(loc=3.5, scale=2.1, size=500)
        out = _standardise(arr)
        assert abs(out.mean()) < 1e-12
        assert abs(out.std(ddof=0) - 1.0) < 1e-12

    def test_constant_series_raises(self) -> None:
        with pytest.raises(ValueError, match="near-zero variance"):
            _standardise(np.full(10, 4.2))


class TestEmpiricalMoments:
    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same shape"):
            _empirical_moments([1, 2, 3], [1, 2])

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            _empirical_moments([0.5], [0.3])

    def test_two_d_raises(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            _empirical_moments(np.zeros((4, 2)), np.zeros((4, 2)))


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
            well_conditioned_pmm.get_abcde(), recovered.get_abcde(), "abcde", strict=True,
        ):
            assert abs(true_v - rec_v) < 0.05, (
                f"param {name}: expected ~{true_v:.4f}, got {rec_v:.4f}"
            )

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
        from prg.classes import estimation as est

        # Force the moments to a known-non-PD tuple. (0.99, 0.5, 0.99, 0.99, 0.99)
        # has det(Gamma) < 0 — confirmed by direct ParamPMM construction.
        monkeypatch.setattr(
            est, "_empirical_moments",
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
            well_conditioned_pmm.get_abcde(), recovered.get_abcde(), "abcde", strict=True,
        ):
            assert abs(true_v - rec_v) < 0.10, (
                f"param {name}: expected ~{true_v:.4f}, got {rec_v:.4f}"
            )

    def test_uses_initial_guess(self, well_conditioned_pmm: ParamPMM) -> None:
        """Starting from the true tuple, the optimiser must not drift
        far away (good likelihood at the start point)."""
        x, y = _simulate_xy(well_conditioned_pmm, n=500, seed=2)
        recovered, _ = estimate_pmm_mle(x, y, x0=well_conditioned_pmm.get_abcde())
        for true_v, rec_v in zip(
            well_conditioned_pmm.get_abcde(), recovered.get_abcde(), strict=True,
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
