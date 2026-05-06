"""Tests for prg.classes.pmm_filter."""

from __future__ import annotations

import numpy as np

from prg.classes.pmm_filter import PMMFilter1D, run_one_experiment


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
