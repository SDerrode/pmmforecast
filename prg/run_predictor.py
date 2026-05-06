"""CLI entry point: filter then forecast a 1D PMM trajectory."""

from __future__ import annotations

import argparse
import concurrent.futures
import os

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import check_th_pmm_hmm
from prg.classes.pmm_predictor import run_one_experiment
from prg.utils.io import set_dir
from prg.utils.parser import add_args_to_parser
from prg.utils.plot import PlotManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter+forecast PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "start_predict_index", "with_2sigma", "n_exp"])
    args = parser.parse_args()

    repobase = args.repobase
    n_samples = args.n_samples
    start_predict_index = args.start_predict_index
    plot = args.plot
    with_2sigma = args.with_2sigma
    n_exp = args.n_exp
    verbose = args.verbose

    if n_exp > 3:
        verbose = 0
        plot = False
    if n_samples < 1:
        print("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)
    if n_samples == 1:
        plot = False
    if start_predict_index < 0:
        print("--start-predict-index must be >= 0; aborting.")
        raise SystemExit(1)

    # Default to a known-valid PMM tuple. Override by editing this list or by
    # extending the parser to accept --param-tuple.
    candidates = [
        (
            0.5454545454545454,
            0.2727272727272727,
            0.09090909090909091,
            0.9090909090909092,
            0.9090909090909092,
        ),
    ]
    accepted = []
    for tup in candidates:
        pmm, hmm = check_th_pmm_hmm(*tup)
        if pmm is not None:
            accepted.append((pmm, hmm))
    if not accepted:
        print("No valid model — aborting.")
        raise SystemExit(1)

    param_str = accepted[0][0].get_abcde_str() if len(accepted) == 1 else ""

    data_dir = os.path.normpath(repobase)
    plot_dir = set_dir(data_dir, "Plot")
    plotter = PlotManager(
        plot, plot_dir, param_str, start_predict_index, with_2sigma=with_2sigma, n_exp=n_exp,
    )

    pmm_mse_x = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_y = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_x = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_y = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_predict: list[float] = []
    hmm_mse_predict: list[float] = []

    with tqdm(total=n_exp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = {
                executor.submit(
                    run_one_experiment, *accepted[0],
                    n_samples, start_predict_index, exp_id, plotter,
                ): exp_id
                for exp_id in range(n_exp)
            }
            for fut in concurrent.futures.as_completed(futures):
                exp_id = futures[fut]
                try:
                    result = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"Experiment {exp_id} raised: {exc}")
                else:
                    pmm_mse_predict.append(result[0])
                    pmm_mse_x[exp_id, :] = result[1]
                    pmm_mse_y[exp_id, :] = result[2]
                    hmm_mse_predict.append(result[3])
                    hmm_mse_x[exp_id, :] = result[4]
                    hmm_mse_y[exp_id, :] = result[5]
                pbar.update(1)

    if len(pmm_mse_predict) > 1:
        if start_predict_index + 1 < n_samples:
            print("mean HMM predict MSE =", round(np.mean(hmm_mse_predict), 3))
            print("mean PMM predict MSE =", round(np.mean(pmm_mse_predict), 3))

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
            pmm_mean_x, pmm_std_x, hmm_mean_x, hmm_std_x,
        )
        plotter.plot_instant_num_mse(
            "NumInstantMeanMSE_FilterPredict_Y",
            pmm_mean_y, pmm_std_y, hmm_mean_y, hmm_std_y,
        )
        plotter.plot_instant_diff_num_mse("NumInstantDiffMSE_FilterPredict", diff_num)

        filename = os.path.join(
            numpy_dir,
            f"NumInstantDiffMSE_FilterPredict_{n_samples}_{start_predict_index}_{n_exp}.npy",
        )
        with open(filename, "wb") as f:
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


if __name__ == "__main__":
    main()
