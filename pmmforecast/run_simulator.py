"""CLI entry point: simulate a 1D PMM and print the empirical mean."""

from __future__ import annotations

import argparse
import concurrent.futures

import numpy as np
from tqdm import tqdm

from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.models.pmm_simulator import PMMSimulator1D
from pmmforecast.utils.cli import add_cli_common_flags, prepare_session
from pmmforecast.utils.config import SessionConfig
from pmmforecast.utils.exceptions import ParamPMMError
from pmmforecast.utils.log import get_logger
from pmmforecast.utils.parser import add_args_to_parser

_LOGGER = get_logger(__name__)


def _run_one(simul_params: ParamPMM, n_samples: int) -> np.ndarray:
    simulator = PMMSimulator1D(simul_params, n_samples)
    samples = np.array(list(simulator.simulate_generator()))
    return samples.mean(axis=0)


def _run(session: SessionConfig) -> tuple[float, float]:
    """Drive the simulator from a :class:`SessionConfig`.

    Splits :func:`main` so the body is callable without going through
    argparse — the test suite uses this to exercise the CLI directly.

    Returns
    -------
    tuple[float, float]
        ``(mean_x, mean_y)`` averaged across ``session.simulation.n_exp``
        experiments.

    Raises
    ------
    SystemExit
        When ``session.model`` is invalid or all experiments fail.
    """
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
        futures = {executor.submit(_run_one, pmm_params, n_samples): exp_id for exp_id in range(n_exp)}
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

    if not means_x:
        _LOGGER.error("all experiments failed")
        raise SystemExit(1)
    mean_x = float(np.mean(means_x))
    mean_y = float(np.mean(means_y))
    _LOGGER.info("mean E[X] = %g", mean_x)
    _LOGGER.info("mean E[Y] = %g", mean_y)
    return mean_x, mean_y


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "n_exp"])
    add_cli_common_flags(parser)
    args = parser.parse_args()

    session = prepare_session(
        args,
        {
            "simulation.n_samples": args.n_samples,
            "simulation.n_exp": args.n_exp,
            "output.repobase": args.repobase,
        },
    )
    _run(session)


if __name__ == "__main__":
    main()
