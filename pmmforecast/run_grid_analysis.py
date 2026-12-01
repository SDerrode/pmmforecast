"""CLI entry point: post-hoc analysis of a grid scan of theoretical results.

Loads ``<root>/lzma/listResultsTh_<grid>_<n_samples>_<start_predict_index>.lzma``
(produced by :mod:`pmmforecast.run_theoretical_error` with ``--grid-samples > 0``)
and prints summary tables of the cohort matched by each
:class:`~pmmforecast.analysis.grid_analysis.GridAnalysis` filter.

The default behaviour is to print every available filter; ``--filter <name>``
narrows to one. Available filter names match the ``GridAnalysis`` method
suffixes:

* ``det_bbt_zero``       — det BBᵀ ≈ 0
* ``det_gamma_zero``     — det Γ ≈ 0
* ``det_a_zero``         — det A ≈ 0
* ``det_lambda_zero``    — det Λ ≈ 0
* ``l1_or_l2_zero``      — filter-MSE quadratic root ≈ 0
* ``constant_filter_mse``— constant filter MSE (σ_1 = σ_2 = …)
* ``zero_filter_mse``    — filter MSE → 0 (with ``--threshold``)
* ``non_one_predict_mse``— prediction MSE stays away from 1 (with ``--threshold``)
"""

from __future__ import annotations

import argparse

from pmmforecast.analysis.grid_analysis import GridAnalysis
from pmmforecast.utils.log import get_logger, setup_logging

_LOGGER = get_logger(__name__)


_FILTERS_NO_ARG = {
    "det_bbt_zero": "models_with_det_bbt_zero",
    "det_gamma_zero": "models_with_det_gamma_zero",
    "det_a_zero": "models_with_det_a_zero",
    "det_lambda_zero": "models_with_det_lambda_zero",
    "constant_filter_mse": "models_with_constant_filtering_mse",
}
_FILTERS_THRESHOLD = {
    "zero_filter_mse": "models_with_zero_filtering_mse",
    "non_one_predict_mse": "models_with_non_one_prediction_mse",
}
_FILTERS_TOLERANCE = {
    "l1_or_l2_zero": "models_with_l1_or_l2_zero",
}
ALL_FILTERS: tuple[str, ...] = (
    *_FILTERS_NO_ARG,
    *_FILTERS_THRESHOLD,
    *_FILTERS_TOLERANCE,
)


def _run(grid: GridAnalysis, *, filters: tuple[str, ...], threshold: float, tol: float) -> None:
    """Run every requested filter on ``grid`` and log the cohort."""
    for name in filters:
        if name in _FILTERS_NO_ARG:
            keys = getattr(grid, _FILTERS_NO_ARG[name])()
        elif name in _FILTERS_THRESHOLD:
            keys = getattr(grid, _FILTERS_THRESHOLD[name])(threshold)
        elif name in _FILTERS_TOLERANCE:
            keys = getattr(grid, _FILTERS_TOLERANCE[name])(tol)
        else:
            _LOGGER.error("unknown filter: %s (expected one of %s)", name, ALL_FILTERS)
            raise SystemExit(1)

        _LOGGER.info("########## filter=%s — %d models ##########", name, len(keys))
        for k in keys[:20]:
            _LOGGER.info("  exp_id=%s  value=%s", k[0], k[1])
        if len(keys) > 20:
            _LOGGER.info("  … and %d more", len(keys) - 20)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse a saved grid scan.")
    parser.add_argument(
        "--root",
        default="",
        help="root directory containing the lzma/ folder (default: cwd)",
    )
    parser.add_argument("--grid-samples", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--start-predict-index", type=int, default=10)
    parser.add_argument(
        "--filter",
        default="all",
        help=(f"name of the filter to apply (default: all). One of: {', '.join(ALL_FILTERS)}, or 'all'."),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="threshold for the zero/non-one MSE filters (default: 0.05)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-7,
        help="tolerance for the l1/l2-zero filter (default: 1e-7)",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        choices=range(0, 3),
        default=1,
        help="verbose level (0=WARNING, 1=INFO, 2=DEBUG)",
    )
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    setup_logging(args.verbose, log_file=args.log_file)

    grid = GridAnalysis.from_lzma(
        args.root,
        args.grid_samples,
        args.n_samples,
        args.start_predict_index,
    )
    _LOGGER.info("loaded GridAnalysis with %d models", len(grid))

    if args.filter == "all":
        filters = ALL_FILTERS
    elif args.filter in ALL_FILTERS:
        filters = (args.filter,)
    else:
        _LOGGER.error(
            "unknown filter: %s (expected 'all' or one of %s)",
            args.filter,
            ALL_FILTERS,
        )
        raise SystemExit(1)

    _run(grid, filters=filters, threshold=args.threshold, tol=args.tol)


if __name__ == "__main__":
    main()
