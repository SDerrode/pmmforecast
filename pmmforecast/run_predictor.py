"""CLI entry point: filter then forecast a 1D PMM trajectory."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pmmforecast.inference.pmm_predictor import run_one_experiment
from pmmforecast.models.param_pmm import check_th_pmm_hmm
from pmmforecast.utils.cli import add_cli_common_flags, prepare_session
from pmmforecast.utils.config import SessionConfig
from pmmforecast.utils.io import set_dir
from pmmforecast.utils.log import get_logger
from pmmforecast.utils.parser import add_args_to_parser
from pmmforecast.utils.plot import PlotManager

_LOGGER = get_logger(__name__)


def _run(session: SessionConfig) -> Path | None:
    """Drive the predictor from a :class:`SessionConfig`.

    Splits :func:`main` so the body is callable without going through
    argparse — the test suite uses this to exercise the CLI directly.

    Returns
    -------
    Path | None
        Path of the numpy bundle written to ``data_dir/Numpy/`` when
        ``n_exp > 1``, or ``None`` when only one experiment ran (no
        averaging worth saving).

    Raises
    ------
    SystemExit
        On invalid model, ``n_samples < 1``, or ``start_predict_index < 0``.
    """
    n_samples = session.simulation.n_samples
    n_exp = session.simulation.n_exp
    start_predict_index = session.predictor.start_predict_index
    plot = session.output.plot
    with_2sigma = session.output.with_2sigma

    if n_exp > 3:
        plot = False
    if n_samples < 1:
        _LOGGER.error("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)
    if n_samples == 1:
        plot = False
    if start_predict_index < 0:
        _LOGGER.error("--start-predict-index must be >= 0; aborting.")
        raise SystemExit(1)

    pmm, hmm = check_th_pmm_hmm(*session.model.as_tuple())
    if pmm is None or hmm is None:
        _LOGGER.error(
            "model %s is invalid; cannot run experiment",
            session.model.as_tuple(),
        )
        raise SystemExit(1)

    _LOGGER.info(
        "predictor run: n_samples=%d, n_exp=%d, start_predict_index=%d, model=%s",
        n_samples,
        n_exp,
        start_predict_index,
        pmm.get_abcde_str(),
    )

    param_str = pmm.get_abcde_str()
    data_dir = os.path.normpath(session.output.repobase)
    plot_dir = set_dir(data_dir, "Plot")
    plotter = PlotManager(
        plot,
        plot_dir,
        param_str,
        start_predict_index,
        with_2sigma=with_2sigma,
        n_exp=n_exp,
    )

    pmm_mse_x = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_y = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_x = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_y = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_predict: list[float] = []
    hmm_mse_predict: list[float] = []

    with tqdm(total=n_exp) as pbar, concurrent.futures.ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(
                run_one_experiment,
                pmm,
                hmm,
                n_samples,
                start_predict_index,
                exp_id,
                plotter,
            ): exp_id
            for exp_id in range(n_exp)
        }
        for fut in concurrent.futures.as_completed(futures):
            exp_id = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                _LOGGER.warning("experiment %d raised: %s", exp_id, exc)
            else:
                pmm_mse_predict.append(result[0])
                pmm_mse_x[exp_id, :] = result[1]
                pmm_mse_y[exp_id, :] = result[2]
                hmm_mse_predict.append(result[3])
                hmm_mse_x[exp_id, :] = result[4]
                hmm_mse_y[exp_id, :] = result[5]
            pbar.update(1)

    if len(pmm_mse_predict) <= 1:
        return None

    if start_predict_index + 1 < n_samples:
        _LOGGER.info("mean HMM predict MSE = %.3f", round(np.mean(hmm_mse_predict), 3))
        _LOGGER.info("mean PMM predict MSE = %.3f", round(np.mean(pmm_mse_predict), 3))

    if n_samples > 1:
        plotter.plot = True
    numpy_dir = set_dir(data_dir, "Numpy")

    pmm_mean_x = np.mean(pmm_mse_x, axis=0)
    hmm_mean_x = np.mean(hmm_mse_x, axis=0)
    pmm_std_x = np.std(pmm_mse_x, axis=0)
    hmm_std_x = np.std(hmm_mse_x, axis=0)
    diff_num = hmm_mean_x - pmm_mean_x
    diff_norm = np.divide(diff_num, pmm_mean_x, out=np.zeros_like(diff_num), where=pmm_mean_x != 0)
    pmm_mean_y = np.mean(pmm_mse_y, axis=0)
    hmm_mean_y = np.mean(hmm_mse_y, axis=0)
    pmm_std_y = np.std(pmm_mse_y, axis=0)
    hmm_std_y = np.std(hmm_mse_y, axis=0)

    plotter.plot_instant_num_mse(
        "NumInstantMeanMSE_FilterPredict_X",
        pmm_mean_x,
        pmm_std_x,
        hmm_mean_x,
        hmm_std_x,
    )
    plotter.plot_instant_num_mse(
        "NumInstantMeanMSE_FilterPredict_Y",
        pmm_mean_y,
        pmm_std_y,
        hmm_mean_y,
        hmm_std_y,
    )
    plotter.plot_instant_diff_num_mse("NumInstantDiffMSE_FilterPredict", diff_num)

    filename = Path(numpy_dir) / (f"NumInstantDiffMSE_FilterPredict_{n_samples}_{start_predict_index}_{n_exp}.npy")
    with filename.open("wb") as f:
        np.savez(
            f,
            PMM_tabMeanMSEInstantFilterPredict_X=pmm_mean_x,
            PMM_tabStdMSEInstantFilterPredict_X=pmm_std_x,
            HMM_tabMeanMSEInstantFilterPredict_X=hmm_mean_x,
            HMM_tabStdMSEInstantFilterPredict_X=hmm_std_x,
            diffNum_PMM_HMM_FilterPredict=diff_num,
            diffnormNum_PMM_HMM_FilterPredict=diff_norm,
            PMM_tabMeanMSEInstantFilterPredict_Y=pmm_mean_y,
            PMM_tabStdMSEInstantFilterPredict_Y=pmm_std_y,
            HMM_tabMeanMSEInstantFilterPredict_Y=hmm_mean_y,
            HMM_tabStdMSEInstantFilterPredict_Y=hmm_std_y,
        )
    _LOGGER.info("wrote %s", filename)
    return filename


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter+forecast PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "start_predict_index", "with_2sigma", "n_exp"])
    add_cli_common_flags(parser)
    args = parser.parse_args()

    session = prepare_session(
        args,
        {
            "simulation.n_samples": args.n_samples,
            "simulation.n_exp": args.n_exp,
            "predictor.start_predict_index": args.start_predict_index,
            "output.repobase": args.repobase,
            "output.plot": args.plot,
            "output.with_2sigma": args.with_2sigma,
        },
    )
    _run(session)


if __name__ == "__main__":
    main()
