"""CLI entry point: post-hoc analysis of a grid scan of theoretical results.

Loads ``lzma/listResultsTh_<grid>_<n_samples>_<start_predict_index>.lzma``
(produced by :mod:`prg.run_theoretical_error` with ``--grid-samples > 0``)
and prints summary tables of models with degenerate determinants etc.
"""

from __future__ import annotations

import argparse

from prg.classes.grid_analysis import GridAnalysis
from prg.utils.log import get_logger, setup_logging

_LOGGER = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse a saved grid scan.")
    parser.add_argument("--root", default="", help="root directory containing lzma/ (default: cwd)")
    parser.add_argument("--grid-samples", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--start-predict-index", type=int, default=10)
    parser.add_argument(
        "--verbose", type=int, choices=range(0, 3), default=1,
        help="verbose level (0–2)",
    )
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    setup_logging(args.verbose, log_file=args.log_file)

    grid = GridAnalysis.from_lzma(
        args.root, args.grid_samples, args.n_samples, args.start_predict_index,
    )

    _LOGGER.info("########### Models with det(BBt) = 0 ###########")
    keys = grid.models_with_det_bbt_zero()
    _LOGGER.info("det_bbt_pmm values: %s", grid.get_parameter(keys, "det_bbt_pmm"))
    pmm_models = grid.get_pmm_models(keys)
    _LOGGER.info("count: %d", len(pmm_models))
    for m in pmm_models:
        _LOGGER.info("  %s", m)

    _LOGGER.info("########### Models with det(A) = 0 ###########")
    keys = grid.models_with_det_a_zero()
    pmm_models = grid.get_pmm_models(keys)
    _LOGGER.info("count: %d", len(pmm_models))
    for m in pmm_models:
        _LOGGER.info("  %s", m)


if __name__ == "__main__":
    main()
