"""Closed-form analysis of Pairwise Markov Models.

This subpackage groups two complementary modules:

* :mod:`~prg.analysis.pmm_theoretical` — :class:`TheoreticalMSE`, the
  closed-form recursion implementing equations (18)-(24) of the paper,
  plus the :class:`FilterLimitQuadratic` dataclass and the
  ``run_one_experiment`` orchestrator.
* :mod:`~prg.analysis.grid_analysis` — :class:`GridAnalysis`, the
  post-hoc cohort filter for the 5-D ``(a, b, c, d, e)`` grid scans
  produced by :mod:`prg.run_theoretical_error`.
"""

from prg.analysis.grid_analysis import GridAnalysis
from prg.analysis.pmm_theoretical import (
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
