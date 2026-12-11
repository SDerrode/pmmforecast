"""Closed-form analysis of Pairwise Markov Models.

This subpackage groups two complementary modules:

* `pmm_theoretical` — `TheoreticalMSE`, the
  closed-form recursion implementing equations (18)-(24) of the paper,
  plus the `FilterLimitQuadratic` dataclass and the
  ``run_one_experiment`` orchestrator.
* `grid_analysis` — `GridAnalysis`, the
  post-hoc cohort filter for the 5-D ``(a, b, c, d, e)`` grid scans
  produced by `pmmforecast.run_theoretical_error`.
"""

from pmmforecast.analysis.grid_analysis import GridAnalysis
from pmmforecast.analysis.pmm_theoretical import (
    FilterLimitQuadratic,
    TheoreticalMSE,
    run_one_experiment,
)

__all__ = [
    "FilterLimitQuadratic",
    "GridAnalysis",
    "TheoreticalMSE",
    "run_one_experiment",
]
