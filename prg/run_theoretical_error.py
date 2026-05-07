"""CLI entry point: theoretical MSE for PMM (single model or grid scan)."""

from __future__ import annotations

import argparse
import concurrent.futures
import lzma
import os
import pickle
from itertools import product
from pathlib import Path

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import ParamPMM, check_th_pmm_hmm
from prg.classes.pmm_predictor import check_num_pmm_hmm
from prg.classes.pmm_theoretical import run_one_experiment
from prg.utils.config import SessionConfig, load_session, merge_cli_overrides
from prg.utils.io import set_dir
from prg.utils.log import get_logger, setup_logging
from prg.utils.parser import add_args_to_parser
from prg.utils.plot import PlotManager

_LOGGER = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Theoretical MSE for PMM — 1D, mean 0, var 1.")
    add_args_to_parser(
        parser,
        [
            "repobase", "n_samples", "start_predict_index",
            "grid_samples", "predict_threshold", "with_2sigma",
        ],
    )
    parser.add_argument("--config", default=None, help="path to a TOML session config")
    parser.add_argument("--log-file", default=None, help="optional log file")
    args = parser.parse_args()

    setup_logging(args.verbose, log_file=args.log_file)

    session = load_session(args.config) if args.config else SessionConfig()
    merge_cli_overrides(
        session,
        **{
            "simulation.n_samples": args.n_samples,
            "predictor.start_predict_index": args.start_predict_index,
            "theoretical.grid_samples": args.grid_samples,
            "theoretical.predict_threshold": args.predict_threshold,
            "output.repobase": args.repobase,
            "output.plot": args.plot,
            "output.with_2sigma": args.with_2sigma,
        },
    )

    n_samples = session.simulation.n_samples
    grid_samples = session.theoretical.grid_samples
    plot = session.output.plot
    with_2sigma = session.output.with_2sigma
    start_predict_index = session.predictor.start_predict_index
    predict_threshold = session.theoretical.predict_threshold

    if grid_samples != 0:
        plot = False
    if n_samples < 1:
        _LOGGER.error("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)
    if n_samples == 1:
        plot = False
    if start_predict_index < 0:
        _LOGGER.error("--start-predict-index must be >= 0; aborting.")
        raise SystemExit(1)

    data_dir = os.path.normpath(session.output.repobase)

    if grid_samples == 0:
        candidates = [session.model.as_tuple()]
    else:
        grid = np.linspace(0.0, 1.0, num=grid_samples + 1, dtype=float)[:-1]
        candidates = list(product(grid, repeat=5))
    _LOGGER.info(
        "theoretical run: n_samples=%d, start_predict_index=%d, "
        "grid_samples=%d, candidates=%d",
        n_samples, start_predict_index, grid_samples, len(candidates),
    )

    accepted: list[tuple[ParamPMM, ParamPMM]] = []
    param_str = ""
    if len(candidates) < 100:
        for tup in candidates:
            pmm, hmm = check_th_pmm_hmm(*tup)
            if pmm is None or hmm is None:
                _LOGGER.error("invalid parameter tuple: %s", tup)
                raise SystemExit(1)
            if check_num_pmm_hmm(pmm, hmm):
                accepted.append((pmm, hmm))
        if len(candidates) == 1 and accepted:
            param_str = accepted[0][0].get_abcde_str()
    else:
        with tqdm(total=len(candidates)) as pbar, concurrent.futures.ProcessPoolExecutor() as executor:
            check_futures = {
                executor.submit(check_th_pmm_hmm, *tup): tup for tup in candidates
            }
            for check_fut in concurrent.futures.as_completed(check_futures):
                tup = check_futures[check_fut]
                try:
                    pmm, hmm = check_fut.result()
                except Exception as exc:
                    _LOGGER.warning("tuple %s raised: %s", tup, exc)
                else:
                    if pmm is not None and hmm is not None and check_num_pmm_hmm(pmm, hmm):
                        accepted.append((pmm, hmm))
                pbar.update(1)
    _LOGGER.info("accepted %d / %d candidates", len(accepted), len(candidates))

    plot_dir = set_dir(data_dir, "Plot")
    plotter = PlotManager(
        plot, plot_dir, param_str, start_predict_index, with_2sigma=with_2sigma,
    )

    results: dict = {}
    if len(accepted) > 100:
        with tqdm(total=len(accepted)) as pbar, concurrent.futures.ProcessPoolExecutor() as executor:
            run_futures = {
                executor.submit(
                    run_one_experiment, pmm_h[0], pmm_h[1],
                    n_samples, start_predict_index, predict_threshold, data_dir, plotter,
                ): (exp_id, pmm_h)
                for exp_id, pmm_h in enumerate(accepted)
            }
            for run_fut in concurrent.futures.as_completed(run_futures):
                exp_id, pmm_h = run_futures[run_fut]
                try:
                    results[exp_id] = run_fut.result()
                except Exception as exc:
                    _LOGGER.warning(
                        "tuple %s raised: %s", pmm_h[0].get_abcde_str_full(), exc,
                    )
                pbar.update(1)
    else:
        for exp_id, pmm_h in enumerate(accepted):
            results[exp_id] = run_one_experiment(
                pmm_h[0], pmm_h[1], n_samples, start_predict_index,
                predict_threshold, data_dir, plotter,
            )

    lzma_dir = Path("lzma")
    lzma_dir.mkdir(parents=True, exist_ok=True)
    filename = lzma_dir / (
        f"listResultsTh_{grid_samples}_{n_samples}_{start_predict_index}.lzma"
    )
    with lzma.open(filename, "wb") as handle:
        pickle.dump(results, handle)
    _LOGGER.info("wrote %s", filename)


if __name__ == "__main__":
    main()
