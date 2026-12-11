"""Model definitions and stochastic simulation for 1D Pairwise Markov Models.

This subpackage groups three complementary modules:

* `param_pmm` — the `ParamPMM` data class (the
  five-tuple ``(a, b, c, d, e)`` with all derived quantities ``A``, ``BBᵀ``,
  ``B``, ``Q₁``, ``Q₂``, ``Γ``, …) plus `ParamPMMGenerator`.
* `pmm_simulator` — `PMMSimulator1D`, the AR-style
  trajectory generator used by tutorials and tests.
* `reference_models` — a public registry of canonical
  ``(a, b, c, d, e)`` tuples (showcase, paper §1, strict HMM, moderate,
  negative b) used by the test suite and tutorials.
"""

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
    "PMMSimulator1D",
    "ParamPMM",
    "ParamPMMGenerator",
    "ReferenceModel",
    "check_cov_matrix",
    "check_th_pmm_hmm",
    "get_reference_model",
]
