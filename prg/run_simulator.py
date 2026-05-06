"""CLI entry point: simulate a 1D PMM and print the empirical mean."""

from __future__ import annotations

import argparse
import concurrent.futures

import numpy as np
from tqdm import tqdm

from prg.classes.param_pmm import ParamPMM, check_th_pmm_hmm
from prg.classes.pmm_simulator import PMMSimulator1D


def _run_one(simul_params: ParamPMM, n_samples: int) -> np.ndarray:
    simulator = PMMSimulator1D(simul_params, n_samples)
    samples = np.array(list(simulator.simulate_generator()))
    return samples.mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate PMM data — 1D, mean 0, var 1.")
    parser.add_argument("--n-samples", type=int, default=1_000_000)
    parser.add_argument("--n-exp", type=int, default=10)
    args = parser.parse_args()

    a, b = 0.9, -0.2
    candidates = [(a, b, a * b * b, a * b, a * b - 0.4)]

    accepted: list[tuple[ParamPMM, ParamPMM]] = []
    for tup in candidates:
        pmm, hmm = check_th_pmm_hmm(*tup)
        if pmm is not None:
            accepted.append((pmm, hmm))

    if not accepted:
        print("No valid model — aborting.")
        raise SystemExit(1)

    pmm_params = accepted[0][0]
    means_x: list[float] = []
    means_y: list[float] = []
    with tqdm(total=args.n_exp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = {
                executor.submit(_run_one, pmm_params, args.n_samples): exp_id
                for exp_id in range(args.n_exp)
            }
            for fut in concurrent.futures.as_completed(futures):
                exp_id = futures[fut]
                try:
                    mean = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"Experiment {exp_id} raised: {exc}")
                else:
                    means_x.append(mean[0])
                    means_y.append(mean[1])
                pbar.update(1)

    print("mean E[X] =", np.mean(means_x))
    print("mean E[Y] =", np.mean(means_y))


if __name__ == "__main__":
    main()
