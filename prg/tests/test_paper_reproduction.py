"""Slow regression test reproducing Table 1 of the paper.

Tagged ``@pytest.mark.slow``: skipped by default to keep the regular
pytest run fast. Execute with ``pytest -m slow`` to run them.

Expected values come from the IEEE CMCSI 2023 paper (and §1 of the
LaTeX companion) computed on **100 000 experiments**:

    | Hypothesis | Prediction MSE |
    |------------|---------------:|
    | HMM        | 0.817          |
    | PMM        | 0.575          |

We use **5 000 experiments** here so the test runs in roughly 60 s
on a typical laptop while still narrowing the empirical mean to
about ±0.01 of the paper headline (the chi-squared estimator's
standard error scales as ``sigma / sqrt(n)``). At ``n_exp = 5000``
sigma_emp ≈ 0.5 / sqrt(5000) ≈ 0.007.

This test is the formal regression guard for the headline scientific
claim of the paper — any silent change in the simulator, filter or
predictor that drifts the average MSE will trip it. It is also the
reproducibility certificate: anyone running ``pytest -m slow`` should
recover the paper numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from prg.classes.param_pmm import check_th_pmm_hmm
from prg.classes.pmm_predictor import PMMPredictor1D


@pytest.mark.slow
def test_reproduce_paper_table1() -> None:
    """Reproduce Table 1 of the IEEE CMCSI 2023 paper at 5 000 experiments."""
    a, b = 0.9, -0.2
    pmm, hmm = check_th_pmm_hmm(a, b, a * b**2, a * b - 0.2, a * b - 0.4)
    assert pmm is not None and hmm is not None, (
        "the second-model PMM must be constructible (regression guard)"
    )

    n_samples = 80
    start = 40
    n_exp = 5_000

    mse_pmm_per_exp = np.zeros(n_exp)
    mse_hmm_per_exp = np.zeros(n_exp)
    for k in range(n_exp):
        # Same seed for both predictors -> same simulated trajectory.
        hmm_predictor = PMMPredictor1D(pmm, hmm, hmm, n_samples, start)
        hmm_predictor.set_seed(k)
        mse_hmm_per_exp[k] = hmm_predictor.run(exp_id=k)[0]

        pmm_predictor = PMMPredictor1D(pmm, pmm, pmm, n_samples, start)
        pmm_predictor.set_seed(k)
        mse_pmm_per_exp[k] = pmm_predictor.run(exp_id=k)[0]

    avg_pmm = float(np.mean(mse_pmm_per_exp))
    avg_hmm = float(np.mean(mse_hmm_per_exp))

    # Paper Table 1 (n_exp = 100 000): HMM = 0.817, PMM = 0.575.
    # At 5 000 runs the empirical standard error is ~0.007; allow ±0.02
    # to absorb seed-dependent finite-sample fluctuations.
    assert abs(avg_hmm - 0.817) < 0.02, (
        f"HMM prediction MSE drift: got {avg_hmm:.4f}, paper Table 1 = 0.817"
    )
    assert abs(avg_pmm - 0.575) < 0.02, (
        f"PMM prediction MSE drift: got {avg_pmm:.4f}, paper Table 1 = 0.575"
    )
