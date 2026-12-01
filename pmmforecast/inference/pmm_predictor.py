"""Bayesian predictor for a 1D Pairwise Markov Model.

Filters until ``start_predict_index`` then forecasts until ``n_samples``.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.utils.exceptions import NumericError, ParamPMMError
from pmmforecast.utils.log import get_logger
from pmmforecast.utils.plot import PlotManager

_LOGGER = get_logger(__name__)


def check_num_pmm_hmm(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int = 5,
    start_predict_index: int = 2,
) -> bool:
    """Numerical sanity-check: make sure the model can be filtered+predicted.

    Returns ``True`` when one short experiment runs to completion. Returns
    ``False`` and logs a ``WARNING`` if a :class:`NumericError`,
    :class:`ParamPMMError`, or any other ``Exception`` interrupts the run.
    Used by the grid scan to skip degenerate tuples without aborting the
    whole sweep.
    """
    try:
        run_one_experiment(pmm_params, hmm_params, n_samples=n_samples, start_predict_index=start_predict_index)
    except (NumericError, ParamPMMError) as exc:
        _LOGGER.warning(
            "model %s rejected by numerical pre-check: %s",
            pmm_params.get_abcde_str_full(),
            exc,
        )
        return False
    except Exception as exc:
        _LOGGER.warning(
            "model %s raised unexpectedly during numerical pre-check: %s",
            pmm_params.get_abcde_str_full(),
            exc,
        )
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
        """Yield n successive prediction covariance matrices.

        Raises :class:`NumericError` if any step produces a NaN/Inf.
        """
        a_matrix = self.predict_params.get_a_matrix()
        bbt = self.predict_params.get_bbt()
        s_n = s_start
        for k in range(0, n):
            s_n = np.dot(a_matrix, np.dot(s_n, a_matrix.T)) + bbt
            if not np.all(np.isfinite(s_n)):
                raise NumericError(f"non-finite S_n at predict step {k}: {s_n.tolist()}")
            yield s_n

    def predict_generator(self) -> Iterator[tuple[float, float, float, float, float, float, float]]:
        """Yield ``(x_n, y_n, E[X_n|Y_1^n] (or prediction), var_xx, cov_xy, var_yy, E[Y_n|Y_1^n] (or prediction))``.

        Up to ``start_predict_index`` the last column is ``y_n`` itself
        (``E[Y_n | Y_1^n] = y_n``). In the forecast region, with split index
        ``n`` and ``Z = (X, Y)``, ``E[Z_{n+k} | Y_1^n] = A^k (E[X_n | Y_1^n], y_n)``:
        column 2 is its X row and column 6 its Y row, and columns 3–5 are the
        entries of ``Var[Z_{n+k} | Y_1^n]``.
        """
        filter_gen = self._filter.filter_generator()

        # Filter until start_predict_index inclusive.
        x_n = y_n = e_filter = var_filter = np.nan
        for _i in range(0, min(self.n_samples, self.start_predict_index + 1)):
            x_n, y_n, e_filter, var_filter, _ = next(filter_gen)
            yield x_n, y_n, e_filter, var_filter, np.nan, np.nan, y_n

        # Then forecast.
        if self.start_predict_index + 1 < self.n_samples:
            n_predict = self.n_samples - (self.start_predict_index + 1)
            power_a_gen = self.predict_params.power_a_generator(n_predict)

            y_at_split = y_n
            e_filter_at_split = e_filter

            # First forecast step.
            a_k = next(power_a_gen)
            e_predict = a_k[0, 0] * e_filter_at_split + a_k[0, 1] * y_at_split
            y_predict = a_k[1, 0] * e_filter_at_split + a_k[1, 1] * y_at_split
            x_n, y_n, _, _, s_n = next(filter_gen)
            yield x_n, y_n, e_predict, s_n[0, 0], s_n[0, 1], s_n[1, 1], y_predict

            # Subsequent steps: continue filtering AND forecasting in lock-step.
            var_predict_gen = self.var_predict_generator(n_predict - 1, s_n)
            for _i in range(self.start_predict_index + 2, self.n_samples):
                a_k = next(power_a_gen)
                e_predict = a_k[0, 0] * e_filter_at_split + a_k[0, 1] * y_at_split
                y_predict = a_k[1, 0] * e_filter_at_split + a_k[1, 1] * y_at_split
                if not (np.isfinite(e_predict) and np.isfinite(y_predict)):
                    raise NumericError(
                        f"non-finite predicted E[Z_{{n+k}}|Y_1^n] at step {_i}: X {e_predict!r}, Y {y_predict!r}"
                    )
                s_n = next(var_predict_gen)
                x_n, y_n, _, _, _ = next(filter_gen)
                yield x_n, y_n, e_predict, s_n[0, 0], s_n[0, 1], s_n[1, 1], y_predict

    def run(
        self,
        exp_id: int,
        plotter: PlotManager | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Run one filter+forecast pass, return ``(mse_predict, mse_x, mse_y)``.

        Per-step diagnostics are emitted at ``DEBUG`` level — set the
        package logger to ``DEBUG`` (``setup_logging(verbose=2)``) to see
        them. The legacy ``verbose`` parameter was removed in v0.11.0 since
        it duplicated the log level.
        """
        gen = self.predict_generator()
        tab = np.array([list(t) for t in gen])

        mse_predict: float = float("nan")
        if len(tab[self.start_predict_index + 1 :, 2]) > 0:
            mse_predict = float(
                np.square(tab[self.start_predict_index + 1 :, 2] - tab[self.start_predict_index + 1 :, 0]).mean()
            )

        if _LOGGER.isEnabledFor(10):  # logging.DEBUG = 10
            _LOGGER.debug("tab=\n%s", tab)
            _LOGGER.debug("tab shape=%s", np.shape(tab))
            mse_filter = np.square(
                tab[0 : min(self.start_predict_index + 1, self.n_samples), 2]
                - tab[0 : min(self.start_predict_index + 1, self.n_samples), 0]
            ).mean()
            _LOGGER.debug("mse_filter=%g", mse_filter)

        if plotter is not None:
            sim_tag = "HMM" if self.simul_params.is_hmm() else "PMM"
            filter_tag = "HMM" if self.filter_params.is_hmm() else "PMM"
            predict_tag = "HMM" if self.predict_params.is_hmm() else "PMM"
            title = f"{sim_tag} simulation ; {filter_tag} filtering ; {predict_tag} prediction"
            filename = (
                f"Simul{sim_tag}_Filter{filter_tag}_Predict{predict_tag}"
                f"_{self.n_samples}_{self.start_predict_index}_{exp_id}.png"
            )
            plotter.plot_x(filename, title, tab, None, mse_predict)

        # Squared errors per instant: filtering estimate up to the split, then
        # forecast. For Y the filtering "estimate" is y_n itself (error 0) and
        # the forecast is column 6 — column 4 is Cov[X, Y], which the Y error
        # was wrongly computed from before 0.22.1.
        mse_x = np.square(tab[:, 2] - tab[:, 0])
        mse_y = np.square(tab[:, 6] - tab[:, 1])
        return mse_predict, mse_x, mse_y


def run_one_experiment(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int,
    start_predict_index: int,
    exp_id: int = -1,
    plotter: PlotManager | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Run filter+forecast for the same trajectory under PMM and HMM assumptions.

    Logs the seed and final prediction MSE for each pass at ``DEBUG`` level.
    """
    hmm_predictor = PMMPredictor1D(pmm_params, hmm_params, hmm_params, n_samples, start_predict_index)
    seed = hmm_predictor.generate_new_seed()
    _LOGGER.debug(
        "predictor experiment exp_id=%d: seed=%d, n_samples=%d, start=%d",
        exp_id,
        seed,
        n_samples,
        start_predict_index,
    )
    hmm_mse_predict, hmm_mse_x, hmm_mse_y = hmm_predictor.run(exp_id, plotter)

    pmm_predictor = PMMPredictor1D(pmm_params, pmm_params, pmm_params, n_samples, start_predict_index)
    pmm_predictor.set_seed(seed)
    pmm_mse_predict, pmm_mse_x, pmm_mse_y = pmm_predictor.run(exp_id, plotter)

    _LOGGER.debug(
        "exp_id=%d final MSE  PMM=%.6f  HMM=%.6f",
        exp_id,
        pmm_mse_predict,
        hmm_mse_predict,
    )
    return (
        pmm_mse_predict,
        pmm_mse_x,
        pmm_mse_y,
        hmm_mse_predict,
        hmm_mse_x,
        hmm_mse_y,
    )
