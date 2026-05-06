"""CLI entry point: post-hoc analysis of a grid scan of theoretical results.

Loads ``lzma/listResultsTh_<grid>_<n_samples>_<start_predict_index>.lzma``
(produced by :mod:`prg.run_theoretical_error` with ``--grid-samples > 0``)
and prints summary tables of models with degenerate determinants etc.
"""

from __future__ import annotations

import argparse

from prg.classes.grid_analysis import GridAnalysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse a saved grid scan.")
    parser.add_argument("--root", default="", help="root directory containing lzma/ (default: cwd)")
    parser.add_argument("--grid-samples", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--start-predict-index", type=int, default=10)
    args = parser.parse_args()

    grid = GridAnalysis(args.root, args.grid_samples, args.n_samples, args.start_predict_index)

    print("\n######### Models with det(BBt) = 0")
    keys = grid.models_with_det_bbt_zero()
    print("det_BBt_PMM:", grid.get_parameter(keys, "det_BBt_PMM"))
    pmm_models = grid.get_pmm_models(keys)
    print("PMM models:", pmm_models)
    print("count:", len(pmm_models))

    print("\n######### Models with det(A) = 0")
    keys = grid.models_with_det_a_zero()
    pmm_models = grid.get_pmm_models(keys)
    print("PMM models:", pmm_models)
    print("count:", len(pmm_models))


if __name__ == "__main__":
    main()
