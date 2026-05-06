"""CLI entry point: filter a 1D PMM trajectory under PMM and HMM hypotheses."""

from __future__ import annotations

import argparse
import concurrent.futures

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import check_th_pmm_hmm
from prg.classes.pmm_filter import run_one_experiment
from prg.utils.parser import add_args_to_parser


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter PMM data — 1D, mean 0, var 1.")
    add_args_to_parser(parser, ["repobase", "n_samples", "with_2sigma", "n_exp"])
    args = parser.parse_args()

    n_samples = args.n_samples
    n_exp = args.n_exp
    if n_samples < 1:
        print("--n-samples must be >= 1; aborting.")
        raise SystemExit(1)

    candidates = [
        (0.5454545454545454, 0.2727272727272727,
         0.09090909090909091, 0.9090909090909092, 0.9090909090909092),
    ]
    accepted = []
    for tup in candidates:
        pmm, hmm = check_th_pmm_hmm(*tup)
        if pmm is not None:
            accepted.append((pmm, hmm))
    if not accepted:
        print("No valid model — aborting.")
        raise SystemExit(1)

    pmm_mse_inst = np.zeros(shape=(n_exp, n_samples))
    hmm_mse_inst = np.zeros(shape=(n_exp, n_samples))
    pmm_mse_means: list[float] = []
    hmm_mse_means: list[float] = []

    with tqdm(total=n_exp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = {
                executor.submit(run_one_experiment, *accepted[0], n_samples): exp_id
                for exp_id in range(n_exp)
            }
            for fut in concurrent.futures.as_completed(futures):
                exp_id = futures[fut]
                try:
                    pmm_mse, hmm_mse = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"Experiment {exp_id} raised: {exc}")
                else:
                    pmm_mse_means.append(pmm_mse.mean())
                    pmm_mse_inst[exp_id, :] = pmm_mse
                    hmm_mse_means.append(hmm_mse.mean())
                    hmm_mse_inst[exp_id, :] = hmm_mse
                pbar.update(1)

    print("mean HMM filter MSE =", round(np.mean(hmm_mse_means), 3))
    print("mean PMM filter MSE =", round(np.mean(pmm_mse_means), 3))


if __name__ == "__main__":
    main()
