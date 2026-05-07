"""CLI entry point: simulate a 1D PMM and print the empirical mean."""

from __future__ import annotations

import argparse
import concurrent.futures

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_simulator import PMMSimulator1D
from prg.utils.config import SessionConfig, load_session, merge_cli_overrides
from prg.utils.exceptions import ParamPMMError
from prg.utils.log import get_logger, setup_logging
from prg.utils.parser import add_args_to_parser

_LOGGER = get_logger(__name__)


def _run_one(simul_params: ParamPMM, n_samples: int) -> np.ndarray:
    simulator = PMMSimulator1D(simul_params, n_samples)
    samples = np.array(list(simulator.simulate_generator()))
    return samples.mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "n_exp"])
    parser.add_argument("--config", default=None, help="path to a TOML session config")
    parser.add_argument("--log-file", default=None, help="optional log file")
    args = parser.parse_args()

    setup_logging(args.verbose, log_file=args.log_file)

    session = load_session(args.config) if args.config else SessionConfig()
    merge_cli_overrides(
        session,
        **{"simulation.n_samples": args.n_samples, "simulation.n_exp": args.n_exp,
           "output.repobase": args.repobase},
    )

    try:
        pmm_params = ParamPMM(*session.model.as_tuple())
    except ParamPMMError as exc:
        _LOGGER.error("invalid model in session: %s", exc)
        raise SystemExit(1) from exc

    n_samples = session.simulation.n_samples
    n_exp = session.simulation.n_exp
    _LOGGER.info("simulator run: n_samples=%d, n_exp=%d", n_samples, n_exp)

    means_x: list[float] = []
    means_y: list[float] = []
    with tqdm(total=n_exp) as pbar, concurrent.futures.ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(_run_one, pmm_params, n_samples): exp_id
            for exp_id in range(n_exp)
        }
        for fut in concurrent.futures.as_completed(futures):
            exp_id = futures[fut]
            try:
                mean = fut.result()
            except Exception as exc:
                _LOGGER.warning("experiment %d raised: %s", exp_id, exc)
            else:
                means_x.append(float(mean[0]))
                means_y.append(float(mean[1]))
            pbar.update(1)

    if means_x:
        _LOGGER.info("mean E[X] = %g", float(np.mean(means_x)))
        _LOGGER.info("mean E[Y] = %g", float(np.mean(means_y)))
    else:
        _LOGGER.error("all experiments failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
