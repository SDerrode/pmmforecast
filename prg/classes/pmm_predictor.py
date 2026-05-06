"""Bayesian predictor for a 1D Pairwise Markov Model.

Filters until ``start_predict_index`` then forecasts until ``n_samples``.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_filter import PMMFilter1D
from prg.utils.plot import PlotManager


def check_num_pmm_hmm(
    pmm_params: ParamPMM, hmm_params: ParamPMM, n_samples: int = 5, start_predict_index: int = 2,
) -> bool:
    """Numerical sanity-check: make sure the model can be filtered+predicted."""
    try:
        run_one_experiment(pmm_params, hmm_params, n_samples=n_samples,
                           start_predict_index=start_predict_index)
    except Exception:  # noqa: BLE001 — research script, swallow numeric explosions
        print(f"Model {pmm_params.get_abcde_str_full()} raised an exception (numeric)")
        return False
    return True


class PMMPredictor1D:
    """Filter then forecast for a 1D PMM."""

    def __init__(
        self,
        simul_params: ParamPMM,
        filter_params: ParamPMM,
        predict_params: ParamPMM,
        n_samples: int,
        start_predict_index: int,
    ) -> None:
        self.predict_params = predict_params
        self.filter_params = filter_params
        self.simul_params = simul_params
        self.n_samples = n_samples
        self.start_predict_index = start_predict_index
        self._filter = PMMFilter1D(simul_params, filter_params, n_samples)

    def generate_new_seed(self) -> int:
        return self._filter.generate_new_seed()

    def set_seed(self, seed: int) -> None:
        self._filter.set_seed(seed)

    def var_predict_generator(self, n: int, s_start: np.ndarray) -> Iterator[np.ndarray]:
        """Yield n successive prediction covariance matrices."""
        a_matrix = self.predict_params.get_a_matrix()
        bbt = self.predict_params.get_bbt()
        s_n = s_start
        for _ in range(0, n):
            s_n = np.dot(a_matrix, np.dot(s_n, a_matrix.T)) + bbt
            yield s_n

    def predict_generator(self) -> Iterator[tuple[float, float, float, float, float, float]]:
        """Yield ``(x_n, y_n, E[X_n|Y_1^n] (or prediction), var_xx, cov_xy, var_yy)``."""
        filter_gen = self._filter.filter_generator()

        # Filter until start_predict_index inclusive.
        x_n = y_n = e_filter = var_filter = np.nan
        for _i in range(0, min(self.n_samples, self.start_predict_index + 1)):
            x_n, y_n, e_filter, var_filter, _ = next(filter_gen)
            yield x_n, y_n, e_filter, var_filter, np.nan, np.nan

        # Then forecast.
        if self.start_predict_index + 1 < self.n_samples:
            n_predict = self.n_samples - (self.start_predict_index + 1)
            power_a_gen = self.predict_params.power_a_generator(n_predict)

            y_at_split = y_n
            e_filter_at_split = e_filter

            # First forecast step.
            a_k = next(power_a_gen)
            e_predict = a_k[0, 0] * e_filter_at_split + a_k[0, 1] * y_at_split
            x_n, y_n, _, _, s_n = next(filter_gen)
            yield x_n, y_n, e_predict, s_n[0, 0], s_n[0, 1], s_n[1, 1]

            # Subsequent steps: continue filtering AND forecasting in lock-step.
            var_predict_gen = self.var_predict_generator(n_predict - 1, s_n)
            for _i in range(self.start_predict_index + 2, self.n_samples):
                a_k = next(power_a_gen)
                e_predict = a_k[0, 0] * e_filter_at_split + a_k[0, 1] * y_at_split
                s_n = next(var_predict_gen)
                x_n, y_n, _, _, _ = next(filter_gen)
                yield x_n, y_n, e_predict, s_n[0, 0], s_n[0, 1], s_n[1, 1]

    def run(self, exp_id: int, plotter: PlotManager | None = None, verbose: int = 0):
        """Run one filter+forecast pass, return ``(mse_predict, mse_x, mse_y)``."""
        gen = self.predict_generator()
        tab = np.array([list(t) for t in gen])

        mse_predict = np.nan
        if len(tab[self.start_predict_index + 1 :, 2]) > 0:
            mse_predict = np.square(
                tab[self.start_predict_index + 1 :, 2]
                - tab[self.start_predict_index + 1 :, 0]
            ).mean()

        if verbose == 2:
            print("tab=", tab)
            print("tab shape=", np.shape(tab))
            mse_filter = np.square(
                tab[0 : min(self.start_predict_index + 1, self.n_samples), 2]
                - tab[0 : min(self.start_predict_index + 1, self.n_samples), 0]
            ).mean()
            print("mse_filter=", mse_filter)

        if plotter is not None:
            sim_tag = "HMM" if self.simul_params.is_hmm() else "PMM"
            filter_tag = "HMM" if self.filter_params.is_hmm() else "PMM"
            predict_tag = "HMM" if self.predict_params.is_hmm() else "PMM"
            title = (
                f"{sim_tag} simulation ; {filter_tag} filtering ; {predict_tag} prediction"
            )
            filename = (
                f"Simul{sim_tag}_Filter{filter_tag}_Predict{predict_tag}"
                f"_{self.n_samples}_{self.start_predict_index}_{exp_id}.png"
            )
            plotter.plot_x(filename, title, tab, None, mse_predict)

        mse_x = np.square(tab[:, 2] - tab[:, 0])
        mse_y = np.square(tab[:, 4] - tab[:, 1])
        return mse_predict, mse_x, mse_y


def run_one_experiment(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int,
    start_predict_index: int,
    exp_id: int = -1,
    plotter: PlotManager | None = None,
):
    """Run filter+forecast for the same trajectory under PMM and HMM assumptions."""
    hmm_predictor = PMMPredictor1D(pmm_params, hmm_params, hmm_params, n_samples, start_predict_index)
    seed = hmm_predictor.generate_new_seed()
    hmm_mse_predict, hmm_mse_x, hmm_mse_y = hmm_predictor.run(exp_id, plotter, verbose=0)

    pmm_predictor = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples, start_predict_index)
    pmm_predictor.set_seed(seed)
    pmm_mse_predict, pmm_mse_x, pmm_mse_y = pmm_predictor.run(exp_id, plotter, verbose=0)

    return (
        pmm_mse_predict, pmm_mse_x, pmm_mse_y,
        hmm_mse_predict, hmm_mse_x, hmm_mse_y,
    )
