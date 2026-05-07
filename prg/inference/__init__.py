"""Bayesian inference and parameter estimation for 1D PMMs.

This subpackage groups the runtime inference machinery:

* :mod:`~prg.inference.pmm_filter` — :class:`PMMFilter1D`, the Bayesian
  filter computing ``E[X_n | Y_1^n]`` and ``Var[X_n | Y_1^n]``.
* :mod:`~prg.inference.pmm_predictor` — :class:`PMMPredictor1D`, the
  forecaster that filters until ``start_predict_index`` then forecasts.
* :mod:`~prg.inference.estimation` — moment-based and maximum-likelihood
  estimators (with both joint X+Y and Y-only flavours).
* :mod:`~prg.inference.hypothesis_test` — likelihood-ratio test of HMM
  (``H₀``) vs PMM (``H₁``), with asymptotic χ² and parametric-bootstrap
  p-values.
"""

from prg.inference.diagnostics import (
    GoodnessOfFitResult,
    compute_innovations,
    jarque_bera_test,
    ljung_box_test,
    pmm_goodness_of_fit,
)
from prg.inference.estimation import (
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
from prg.inference.hypothesis_test import (
    LRTResult,
    bootstrap_lrt_p_value,
    likelihood_ratio_test_hmm_vs_pmm,
)
from prg.inference.pmm_filter import PMMFilter1D
from prg.inference.pmm_predictor import PMMPredictor1D

__all__ = [
    "GoodnessOfFitResult",
    "LRTResult",
    "PMMFilter1D",
    "PMMPredictor1D",
    "aic_bic",
    "bootstrap_lrt_p_value",
    "compute_innovations",
    "compute_standard_errors",
    "confidence_intervals",
    "empirical_moments",
    "estimate_pmm_from_moments",
    "estimate_pmm_mle",
    "estimate_pmm_mle_y_only",
    "jarque_bera_test",
    "likelihood_ratio_test_hmm_vs_pmm",
    "ljung_box_test",
    "neg_log_likelihood_xy",
    "neg_log_likelihood_y_only",
    "pmm_goodness_of_fit",
    "standardise",
]
