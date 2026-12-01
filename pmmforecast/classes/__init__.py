"""Backward-compatibility shim for the legacy ``pmmforecast.classes`` namespace.

The package's classes were split in v0.18.0 into three focussed
subpackages :

* :mod:`pmmforecast.models` — :class:`ParamPMM`, :class:`PMMSimulator1D`,
  :class:`ReferenceModel` and the reference-models registry.
* :mod:`pmmforecast.inference` — :class:`PMMFilter1D`, :class:`PMMPredictor1D`,
  the estimation API (:func:`estimate_pmm_*`, :func:`neg_log_likelihood_*`)
  and the LRT (:func:`likelihood_ratio_test_hmm_vs_pmm`,
  :func:`bootstrap_lrt_p_value`).
* :mod:`pmmforecast.analysis` — :class:`TheoreticalMSE`, :class:`GridAnalysis`,
  :class:`FilterLimitQuadratic` and the closed-form recursions.

This module re-exports the public symbols from those new homes so any
existing code doing ``from pmmforecast.classes import ParamPMM`` keeps working.
**New code should import from the new packages directly** — the names
are identical, only the module path changes.

The deeper ``from pmmforecast.classes.<module> import X`` paths are also
preserved as thin shim modules in this package (one ``import *`` line
each) so notebooks and external callers do not break.
"""

from pmmforecast.analysis.grid_analysis import GridAnalysis
from pmmforecast.analysis.pmm_theoretical import (
    FilterLimitQuadratic,
    TheoreticalMSE,
    run_one_experiment,
)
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
from pmmforecast.inference.hypothesis_test import (
    LRTResult,
    bootstrap_lrt_p_value,
    likelihood_ratio_test_hmm_vs_pmm,
)
from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.inference.pmm_predictor import PMMPredictor1D
from pmmforecast.models.param_pmm import (
    ParamPMM,
    ParamPMMGenerator,
    check_cov_matrix,
    check_th_pmm_hmm,
)
from pmmforecast.models.pmm_simulator import PMMSimulator1D
from pmmforecast.models.reference_models import (
    REFERENCE_MODELS,
    ReferenceModel,
    get_reference_model,
)

__all__ = [
    "REFERENCE_MODELS",
    "FilterLimitQuadratic",
    "GridAnalysis",
    "LRTResult",
    "PMMFilter1D",
    "PMMPredictor1D",
    "PMMSimulator1D",
    "ParamPMM",
    "ParamPMMGenerator",
    "ReferenceModel",
    "TheoreticalMSE",
    "aic_bic",
    "bootstrap_lrt_p_value",
    "check_cov_matrix",
    "check_th_pmm_hmm",
    "compute_standard_errors",
    "confidence_intervals",
    "empirical_moments",
    "estimate_pmm_from_moments",
    "estimate_pmm_mle",
    "estimate_pmm_mle_y_only",
    "get_reference_model",
    "likelihood_ratio_test_hmm_vs_pmm",
    "neg_log_likelihood_xy",
    "neg_log_likelihood_y_only",
    "run_one_experiment",
    "standardise",
]
