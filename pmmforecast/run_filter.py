"""CLI entry point: filter a 1D PMM trajectory under PMM and HMM hypotheses."""

from __future__ import annotations

import argparse
import concurrent.futures

import numpy as np
from tqdm import tqdm

from pmmforecast.inference.pmm_filter import run_one_experiment
from pmmforecast.models.param_pmm import check_th_pmm_hmm
from pmmforecast.utils.cli import add_cli_common_flags, prepare_session
from pmmforecast.utils.config import SessionConfig
from pmmforecast.utils.log import get_logger
from pmmforecast.utils.parser import add_args_to_parser

_LOGGER = get_logger(__name__)


def _run(session: SessionConfig) -> tuple[float, float]:
    """Drive the filter from a :class:`SessionConfig`.

    Splits :func:`main` so the body is callable without going through
    argparse — the test suite uses this to exercise the CLI directly.

    Returns
    -------
    tuple[float, float]
        ``(mean_pmm_mse, mean_hmm_mse)`` averaged over
        ``session.simulation.n_exp`` experiments.

    Raises
    ------
    SystemExit
        When ``session.model`` is invalid, ``n_samples < 1``, or all
        experiments fail.
    """
    n_samples = session.simulation.n_samples
    n_exp = session.simulation.n_exp
    if n_samples < 1:
        _LOGGER.error("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)

    pmm, hmm = check_th_pmm_hmm(*session.model.as_tuple())
    if pmm is None or hmm is None:
        _LOGGER.error(
            "model %s is invalid; cannot run experiment",
            session.model.as_tuple(),
        )
        raise SystemExit(1)
    _LOGGER.info(
        "filter run: n_samples=%d, n_exp=%d, model=%s",
        n_samples,
        n_exp,
        pmm.get_abcde_str(),
    )

    pmm_mse_inst = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_inst = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_means: list[float] = []
    hmm_mse_means: list[float] = []

    with tqdm(total=n_exp) as pbar, concurrent.futures.ProcessPoolExecutor() as executor:
        futures = {executor.submit(run_one_experiment, pmm, hmm, n_samples): exp_id for exp_id in range(n_exp)}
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

    if not pmm_mse_means:
        _LOGGER.error("all experiments failed")
        raise SystemExit(1)
    mean_hmm = float(np.mean(hmm_mse_means))
    mean_pmm = float(np.mean(pmm_mse_means))
    _LOGGER.info("mean HMM filter MSE = %.3f", round(mean_hmm, 3))
    _LOGGER.info("mean PMM filter MSE = %.3f", round(mean_pmm, 3))
    return mean_pmm, mean_hmm


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "with_2sigma", "n_exp"])
    add_cli_common_flags(parser)
    args = parser.parse_args()

    session = prepare_session(
        args,
        {
            "simulation.n_samples": args.n_samples,
            "simulation.n_exp": args.n_exp,
            "output.repobase": args.repobase,
            "output.with_2sigma": args.with_2sigma,
        },
    )
    _run(session)


if __name__ == "__main__":
    main()
