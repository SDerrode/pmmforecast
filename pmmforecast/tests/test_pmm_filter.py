"""Tests for pmmforecast.inference.pmm_filter."""

from __future__ import annotations

import numpy as np
import pytest

from pmmforecast.inference.pmm_filter import PMMFilter1D, run_one_experiment
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.utils.exceptions import NumericError


class TestFilter:
    def test_filter_mse_nonneg(self, pmm_params) -> None:
        flt = PMMFilter1D(pmm_params, pmm_params, n_samples=30)
        flt.set_seed(42)
        mse = flt.run()
        assert np.all(mse >= 0)
        assert mse.shape == (30,)

    def test_filter_seed_reproducibility(self, pmm_params) -> None:
        a = PMMFilter1D(pmm_params, pmm_params, n_samples=30)
        a.set_seed(7)
        b = PMMFilter1D(pmm_params, pmm_params, n_samples=30)
        b.set_seed(7)
        np.testing.assert_array_equal(a.run(), b.run())

    def test_var_filter_generator_yields_n_samples(self, pmm_params) -> None:
        flt = PMMFilter1D(None, pmm_params, n_samples=12)
        out = list(flt.var_filter_generator())
        assert len(out) == 12
        for var, s_n in out:
            assert var >= 0
            assert s_n.shape == (2, 2)


class TestFilterObservations:
    """Cover the new external-Y entry point added in v0.7.0."""

    def test_no_simulator_required(self, pmm_params) -> None:
        """``filter_observations`` works on a filter with simul_params=None."""
        n = 20
        flt = PMMFilter1D(None, pmm_params, n)
        y = np.linspace(-1.0, 1.0, n)
        e_filter, var_filter, s_arr = flt.filter_observations(y)
        assert e_filter.shape == (n,)
        assert var_filter.shape == (n,)
        assert s_arr.shape == (n, 2, 2)
        assert np.all(np.isfinite(e_filter))
        assert np.all(var_filter >= 0)

    def test_wrong_length_raises(self, pmm_params) -> None:
        flt = PMMFilter1D(None, pmm_params, n_samples=10)
        with pytest.raises(ValueError, match="length 10"):
            flt.filter_observations(np.zeros(7))

    def test_non_finite_raises(self, pmm_params) -> None:
        flt = PMMFilter1D(None, pmm_params, n_samples=5)
        bad = np.array([0.0, 0.0, np.inf, 0.0, 0.0])
        with pytest.raises(NumericError):
            flt.filter_observations(bad)

    def test_parity_with_filter_generator(self, pmm_params) -> None:
        """``filter_observations`` and ``filter_generator`` agree on the
        same Y trajectory.

        This is the central regression test: external-Y filtering and
        simulator-driven filtering must produce identical
        ``(e_filter, var_filter, S)`` arrays when fed the same Y.
        """
        n = 50

        # First: capture a simulator-driven trajectory through filter_generator.
        seeded_filter = PMMFilter1D(pmm_params, pmm_params, n)
        seeded_filter.set_seed(123)
        gen_rows = list(seeded_filter.filter_generator())
        x_sim = np.array([row[0] for row in gen_rows])
        y_sim = np.array([row[1] for row in gen_rows])
        e_gen = np.array([row[2] for row in gen_rows])
        var_gen = np.array([row[3] for row in gen_rows])
        s_gen = np.array([row[4] for row in gen_rows])

        # Second: feed the captured Y back through filter_observations on a
        # simulator-less filter.
        replay_filter = PMMFilter1D(None, pmm_params, n)
        e_obs, var_obs, s_obs = replay_filter.filter_observations(y_sim)

        np.testing.assert_allclose(e_obs, e_gen, atol=1e-12)
        np.testing.assert_allclose(var_obs, var_gen, atol=1e-12)
        np.testing.assert_allclose(s_obs, s_gen, atol=1e-12)

        # And: x_sim is non-trivial (sanity — the simulator did emit values).
        assert not np.allclose(x_sim, 0.0)

    def test_accepts_list_input(self, pmm_params) -> None:
        """Lists / iterables are coerced to ``np.ndarray`` internally."""
        flt = PMMFilter1D(None, pmm_params, n_samples=4)
        out = flt.filter_observations([0.1, -0.2, 0.0, 0.3])
        assert out[0].shape == (4,)


class TestSimulatorRequired:
    """``simul_params=None`` is fine for the deterministic / external paths
    but must error clearly for the stochastic ones."""

    def test_filter_generator_without_simulator_raises(self, pmm_params) -> None:
        flt = PMMFilter1D(None, pmm_params, n_samples=5)
        with pytest.raises(RuntimeError, match="simul_params=None"):
            list(flt.filter_generator())

    def test_set_seed_without_simulator_raises(self, pmm_params) -> None:
        flt = PMMFilter1D(None, pmm_params, n_samples=5)
        with pytest.raises(RuntimeError, match="simul_params=None"):
            flt.set_seed(42)


class TestPMMVsHMM:
    """Sanity check on the paper's central claim.

    Under data simulated from a *PMM*, filtering with the PMM hypothesis
    should give a smaller MSE than filtering with the HMM hypothesis on
    average. This is the noisy version of Theorem ... in the IEEE CMCSI 2023
    paper. We average over enough trajectories to make the test reliable.
    """

    def test_pmm_filter_outperforms_hmm_on_pmm_data(self, pmm_params, hmm_params) -> None:
        n_runs = 60
        n_samples = 200
        pmm_means: list[float] = []
        hmm_means: list[float] = []

        for _ in range(n_runs):
            pmm_mse, hmm_mse = run_one_experiment(pmm_params, hmm_params, n_samples)
            pmm_means.append(pmm_mse.mean())
            hmm_means.append(hmm_mse.mean())

        assert np.mean(pmm_means) < np.mean(hmm_means)


# ---------------------------------------------------------------------------
# Missing observations (NaN) — checked against exact Gaussian conditioning
# ---------------------------------------------------------------------------


def _joint_moments(params: ParamPMM, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean and covariance of the stacked ``(Z_0, ..., Z_{n-1})``."""
    a = params.get_a_matrix()
    var = [params.get_gamma_0()]
    mu = [params.get_mu_0()]
    for _ in range(1, n):
        var.append(a @ var[-1] @ a.T + params.get_bbt())
        mu.append(a @ mu[-1])
    cov = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(i + 1):
            blk = np.linalg.matrix_power(a, i - j) @ var[j]
            cov[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = blk
            cov[2 * j : 2 * j + 2, 2 * i : 2 * i + 2] = blk.T
    return np.concatenate(mu), cov


def _condition(mu: np.ndarray, cov: np.ndarray, k: int, obs: list[int], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``E[Z_k | Y_obs]`` and ``Var[Z_k | Y_obs]`` by direct Gaussian conditioning."""
    tgt = [2 * k, 2 * k + 1]
    if not obs:
        return mu[tgt], cov[np.ix_(tgt, tgt)]
    yi = [2 * j + 1 for j in obs]
    gain = cov[np.ix_(tgt, yi)] @ np.linalg.inv(cov[np.ix_(yi, yi)])
    return mu[tgt] + gain @ (y[obs] - mu[yi]), cov[np.ix_(tgt, tgt)] - gain @ cov[np.ix_(yi, tgt)]


_MISSING_PATTERNS = {
    "none": [],
    "isolated": [3, 9, 15],
    "run": list(range(6, 13)),
    "start": [0, 1, 2],
    "end": [21, 22, 23, 24],
    "heavy": [0, 2, 3, 5, 7, 8, 10, 11, 13, 14, 16, 18, 19, 21, 23],
}


class TestMissingObservations:
    @pytest.mark.parametrize("pattern", list(_MISSING_PATTERNS))
    @pytest.mark.parametrize(
        "tup", [(0.5, 0.3, 0.6, 0.2, 0.4), (0.8, 0.5, 0.7, 0.35, 0.6), (0.2, -0.4, -0.5, 0.3, -0.1)]
    )
    def test_filter_state_matches_exact_conditioning(self, tup: tuple[float, ...], pattern: str) -> None:
        n = 25
        params = ParamPMM(*tup)
        y = np.random.default_rng(len(pattern)).normal(size=n)
        y[_MISSING_PATTERNS[pattern]] = np.nan
        obs = [j for j in range(n) if not np.isnan(y[j])]
        state = PMMFilter1D(None, params, n).filter_state(y)
        mu, cov = _joint_moments(params, n)
        for k in range(n):
            m, c = _condition(mu, cov, k, [j for j in obs if j <= k], y)
            pm, pc = _condition(mu, cov, k, [j for j in obs if j < k], y)
            np.testing.assert_allclose(state.mean[k], m, atol=1e-12)
            np.testing.assert_allclose(state.cov[k], c, atol=1e-12)
            np.testing.assert_allclose(state.pred_mean[k], pm, atol=1e-12)
            np.testing.assert_allclose(state.pred_cov[k], pc, atol=1e-12)
        yi = [2 * j + 1 for j in obs]
        resid = y[obs] - mu[yi]
        cov_y = cov[np.ix_(yi, yi)]
        exact_nll = 0.5 * (
            resid @ np.linalg.solve(cov_y, resid) + np.linalg.slogdet(cov_y)[1] + len(obs) * np.log(2 * np.pi)
        )
        assert state.nll == pytest.approx(exact_nll, rel=1e-12)
        np.testing.assert_array_equal(state.observed, ~np.isnan(y))

    @pytest.mark.parametrize("pattern", ["none", "end", "heavy"])
    def test_forecast_matches_exact_conditioning(self, pattern: str) -> None:
        n, horizon = 25, 4
        params = ParamPMM(0.5, 0.3, 0.6, 0.2, 0.4)
        y = np.random.default_rng(7).normal(size=n)
        y[_MISSING_PATTERNS[pattern]] = np.nan
        obs = [j for j in range(n) if not np.isnan(y[j])]
        mean, cov = PMMFilter1D(None, params, n).forecast(y, horizon)
        assert mean.shape == (horizon, 2)
        assert cov.shape == (horizon, 2, 2)
        mu, joint_cov = _joint_moments(params, n + horizon)
        y_padded = np.concatenate([y, np.full(horizon, np.nan)])
        for h in range(horizon):
            m, c = _condition(mu, joint_cov, n + h, obs, y_padded)
            np.testing.assert_allclose(mean[h], m, atol=1e-12)
            np.testing.assert_allclose(cov[h], c, atol=1e-12)

    def test_filter_observations_with_gaps_is_finite(self, pmm_params) -> None:
        y = np.linspace(-1.0, 1.0, 30)
        y[[0, 10, 11, 29]] = np.nan
        e_filter, var_filter, s_arr = PMMFilter1D(None, pmm_params, 30).filter_observations(y)
        assert np.all(np.isfinite(e_filter))
        assert np.all(np.isfinite(var_filter))
        assert np.all(np.isfinite(s_arr))

    def test_all_missing_raises(self, pmm_params) -> None:
        with pytest.raises(ValueError, match="no observed"):
            PMMFilter1D(None, pmm_params, 5).filter_state(np.full(5, np.nan))

    def test_forecast_rejects_non_positive_horizon(self, pmm_params) -> None:
        with pytest.raises(ValueError, match="horizon"):
            PMMFilter1D(None, pmm_params, 5).forecast(np.zeros(5), 0)
