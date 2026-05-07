"""Tests for prg.classes.hypothesis_test."""

from __future__ import annotations

import numpy as np
import pytest

from prg.classes.hypothesis_test import (
    LRTResult,
    bootstrap_lrt_p_value,
    likelihood_ratio_test_hmm_vs_pmm,
)
from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_simulator import PMMSimulator1D


def _simulate_xy(params: ParamPMM, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    sim = PMMSimulator1D(params, n_samples=n)
    sim.set_seed(seed)
    traj = np.array(list(sim.simulate_generator()))
    return traj[:, 0], traj[:, 1]


# Reuse the well-conditioned tuple from test_estimation; defined here too so
# the test module is self-contained.
@pytest.fixture
def well_conditioned_pmm() -> ParamPMM:
    return ParamPMM(0.5, 0.3, 0.1, 0.4, 0.2)


class TestLikelihoodRatioTest:
    def test_pmm_data_rejects_hmm_null(self, well_conditioned_pmm: ParamPMM) -> None:
        """A non-HMM PMM should be detected: small p-value, large statistic."""
        x, y = _simulate_xy(well_conditioned_pmm, n=2000, seed=42)
        result = likelihood_ratio_test_hmm_vs_pmm(x, y)
        assert isinstance(result, LRTResult)
        # chi^2(3) at alpha=0.05 -> 7.81; we want the statistic well above it.
        assert result.statistic > 7.81, (
            f"PMM data did not produce a significant LRT statistic: got {result.statistic:.2f}"
        )
        assert result.p_value < 0.05

    def test_hmm_data_does_not_reject_h0(self) -> None:
        """A genuine HMM should NOT be flagged: typically large p-value."""
        a, b = 0.6, 0.3
        hmm = ParamPMM(a, b, a * b * b, a * b, a * b)
        x, y = _simulate_xy(hmm, n=2000, seed=0)
        result = likelihood_ratio_test_hmm_vs_pmm(x, y)
        # Loose threshold; chi^2(3) at p=0.001 -> ~16.3, very rare under H0.
        assert result.p_value > 0.001, (
            f"HMM data falsely rejected H0: stat={result.statistic:.2f}, "
            f"p={result.p_value:.3f}"
        )

    def test_result_dataclass_has_expected_fields(self, well_conditioned_pmm: ParamPMM) -> None:
        x, y = _simulate_xy(well_conditioned_pmm, n=500, seed=1)
        result = likelihood_ratio_test_hmm_vs_pmm(x, y)
        assert result.df == 3
        assert isinstance(result.pmm_params, ParamPMM)
        assert isinstance(result.hmm_params, ParamPMM)
        assert result.hmm_params.is_hmm()
        assert result.statistic >= -1e-6  # numerically may be very slightly negative.
        assert 0.0 <= result.p_value <= 1.0
        # log L_PMM ≥ log L_HMM (PMM is a superset).
        assert result.log_likelihood_pmm >= result.log_likelihood_hmm - 1e-6

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 5"):
            likelihood_ratio_test_hmm_vs_pmm([1.0, 2.0], [3.0, 4.0])

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            likelihood_ratio_test_hmm_vs_pmm([1.0, 2.0, 3.0], [1.0, 2.0])


class TestBootstrap:
    def test_bootstrap_pmm_data_rejects_h0(self, well_conditioned_pmm: ParamPMM) -> None:
        """Bootstrap on non-HMM PMM data should give a small p-value."""
        x, y = _simulate_xy(well_conditioned_pmm, n=500, seed=7)
        t_obs, p_value, t_boot = bootstrap_lrt_p_value(x, y, n_bootstrap=30, seed=0)
        assert t_obs > 0
        assert 0.0 <= p_value <= 1.0
        assert t_boot.shape == (30,)
        assert p_value < 0.20  # at n=500 the test is reasonably powered.

    def test_bootstrap_hmm_data_does_not_reject(self) -> None:
        """Bootstrap on HMM data should give a moderate-to-large p-value."""
        a, b = 0.6, 0.3
        hmm = ParamPMM(a, b, a * b * b, a * b, a * b)
        x, y = _simulate_xy(hmm, n=500, seed=11)
        _t_obs, p_value, _t_boot = bootstrap_lrt_p_value(x, y, n_bootstrap=30, seed=0)
        assert p_value > 0.05, (
            f"HMM data falsely rejected by bootstrap: p={p_value:.3f}"
        )
