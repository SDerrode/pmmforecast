"""CLI entry point: theoretical MSE for PMM (single model or grid scan)."""

from __future__ import annotations

import argparse
import concurrent.futures
import lzma
import os
import pickle
from itertools import product

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import check_th_pmm_hmm
from prg.classes.pmm_predictor import check_num_pmm_hmm
from prg.classes.pmm_theoretical import run_one_experiment
from prg.utils.io import set_dir
from prg.utils.parser import add_args_to_parser
from prg.utils.plot import PlotManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Theoretical MSE for PMM — 1D, mean 0, var 1.")
    add_args_to_parser(
        parser,
        [
            "repobase", "n_samples", "start_predict_index",
            "grid_samples", "predict_threshold", "with_2sigma",
        ],
    )
    args = parser.parse_args()

    repobase = args.repobase
    n_samples = args.n_samples
    grid_samples = args.grid_samples
    plot = args.plot
    with_2sigma = args.with_2sigma
    start_predict_index = args.start_predict_index
    predict_threshold = args.predict_threshold

    if grid_samples != 0:
        plot = False
    if n_samples < 1:
        print("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)
    if n_samples == 1:
        plot = False
    if start_predict_index < 0:
        print("--start-predict-index must be >= 0; aborting.")
        raise SystemExit(1)

    data_dir = os.path.normpath(repobase)

    if grid_samples == 0:
        candidates = [(0.5, 0.8, 0.7000000000000001, 0.7000000000000001, 0.5)]
    else:
        grid = np.linspace(0.0, 1.0, num=grid_samples + 1, dtype=float)[:-1]
        candidates = list(product(grid, repeat=5))

    accepted = []
    param_str = ""
    if len(candidates) < 100:
        for tup in candidates:
            pmm, hmm = check_th_pmm_hmm(*tup)
            if pmm is None:
                print("Invalid parameter tuple:", tup)
                raise SystemExit(1)
            if check_num_pmm_hmm(pmm, hmm):
                accepted.append((pmm, hmm))
        if len(candidates) == 1 and accepted:
            param_str = accepted[0][0].get_abcde_str()
    else:
        with tqdm(total=len(candidates)) as pbar:
            with concurrent.futures.ProcessPoolExecutor() as executor:
                futures = {executor.submit(check_th_pmm_hmm, *tup): tup for tup in candidates}
                for fut in concurrent.futures.as_completed(futures):
                    tup = futures[fut]
                    try:
                        pmm, hmm = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        print(f"{tup} raised: {exc}")
                    else:
                        if pmm is not None and check_num_pmm_hmm(pmm, hmm):
                            accepted.append((pmm, hmm))
                    pbar.update(1)

    plot_dir = set_dir(data_dir, "Plot")
    plotter = PlotManager(
        plot, plot_dir, param_str, start_predict_index, with_2sigma=with_2sigma,
    )

    results: dict = {}
    if len(accepted) > 100:
        with tqdm(total=len(accepted)) as pbar:
            with concurrent.futures.ProcessPoolExecutor() as executor:
                futures = {
                    executor.submit(
                        run_one_experiment, params[0], params[1],
                        n_samples, start_predict_index, predict_threshold, data_dir, plotter,
                    ): (exp_id, params)
                    for exp_id, params in enumerate(accepted)
                }
                for fut in concurrent.futures.as_completed(futures):
                    exp_id, params = futures[fut]
                    try:
                        results[exp_id] = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        print(f"Tuple {params[0].get_abcde_str_full()} raised: {exc}")
                    pbar.update(1)
    else:
        for exp_id, params in enumerate(accepted):
            results[exp_id] = run_one_experiment(
                params[0], params[1], n_samples, start_predict_index,
                predict_threshold, data_dir, plotter,
            )

    lzma_dir = os.path.normpath("lzma")
    os.makedirs(lzma_dir, exist_ok=True)
    filename = os.path.join(
        lzma_dir, f"listResultsTh_{grid_samples}_{n_samples}_{start_predict_index}.lzma"
    )
    with lzma.open(filename, "wb") as handle:
        pickle.dump(results, handle)


if __name__ == "__main__":
    main()
