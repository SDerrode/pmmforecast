"""CLI entry point: filter a 1D PMM trajectory under PMM and HMM hypotheses."""

from __future__ import annotations

import argparse
import concurrent.futures

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import check_th_pmm_hmm
from prg.classes.pmm_filter import run_one_experiment
from prg.utils.config import SessionConfig, load_session, merge_cli_overrides
from prg.utils.log import get_logger, setup_logging
from prg.utils.parser import add_args_to_parser

_LOGGER = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "with_2sigma", "n_exp"])
    parser.add_argument("--config", default=None, help="path to a TOML session config")
    parser.add_argument("--log-file", default=None, help="optional log file")
    args = parser.parse_args()

    setup_logging(args.verbose, log_file=args.log_file)

    session = load_session(args.config) if args.config else SessionConfig()
    merge_cli_overrides(
        session,
        **{
            "simulation.n_samples": args.n_samples,
            "simulation.n_exp": args.n_exp,
            "output.repobase": args.repobase,
            "output.with_2sigma": args.with_2sigma,
        },
    )

    n_samples = session.simulation.n_samples
    n_exp = session.simulation.n_exp
    if n_samples < 1:
        _LOGGER.error("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)

    pmm, hmm = check_th_pmm_hmm(*session.model.as_tuple())
    if pmm is None or hmm is None:
        _LOGGER.error(
            "model %s is invalid; cannot run experiment", session.model.as_tuple(),
        )
        raise SystemExit(1)
    _LOGGER.info(
        "filter run: n_samples=%d, n_exp=%d, model=%s",
        n_samples, n_exp, pmm.get_abcde_str(),
    )

    pmm_mse_inst = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_inst = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_means: list[float] = []
    hmm_mse_means: list[float] = []

    with tqdm(total=n_exp) as pbar, concurrent.futures.ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(run_one_experiment, pmm, hmm, n_samples): exp_id
            for exp_id in range(n_exp)
        }
        for fut in concurrent.futures.as_completed(futures):
            exp_id = futures[fut]
            try:
                pmm_mse, hmm_mse = fut.result()
            except Exception as exc:
                _LOGGER.warning("experiment %d raised: %s", exp_id, exc)
            else:
                pmm_mse_means.append(pmm_mse.mean())
                pmm_mse_inst[exp_id, :] = pmm_mse
                hmm_mse_means.append(hmm_mse.mean())
                hmm_mse_inst[exp_id, :] = hmm_mse
            pbar.update(1)

    if pmm_mse_means:
        _LOGGER.info("mean HMM filter MSE = %.3f", round(np.mean(hmm_mse_means), 3))
        _LOGGER.info("mean PMM filter MSE = %.3f", round(np.mean(pmm_mse_means), 3))
    else:
        _LOGGER.error("all experiments failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
