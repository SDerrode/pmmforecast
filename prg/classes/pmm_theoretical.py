"""Theoretical (closed-form) MSE recursion for PMM filtering and prediction.

Implements equations (18)–(24) of the IEEE CMCSI 2023 paper, computing the
covariance scalars ``Gamma`` between conditional expectations of the PMM and
HMM models, and the analytic prediction MSE.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import scipy as sp

from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_filter import PMMFilter1D
from prg.classes.pmm_predictor import PMMPredictor1D
from prg.utils.parser import EPS
from prg.utils.plot import PlotManager


class TheoreticalMSE:
    """Closed-form MSE recursion for one PMM model.

    Computes the covariance table ``Gamma_{i,n}`` between filtered/predicted
    estimators, then the corresponding instantaneous MSE.
    """

    def __init__(self, pmm_params: ParamPMM, n_samples: int, start_predict_index: int) -> None:
        self._params = pmm_params
        self._n_samples = n_samples
        self._start_predict_index = start_predict_index
        self._min_index = min(self._n_samples, self._start_predict_index + 1)

        # Filtering state (matrix A coefficients and BBt entries).
        self._a_matrix = pmm_params.get_a_matrix()
        self._b = pmm_params.get_b()
        self._beta_1, self._beta_2, self._beta_3 = pmm_params.get_beta_123()
        self._alpha_1, self._alpha_2, self._alpha_3, self._alpha_4 = pmm_params.get_alpha_1234()

    # -------------------------------------------- closed-form Gamma recursion

    def compute_gamma_n_n(
        self, var_filter_gen: Iterator[tuple[float, np.ndarray]],
    ) -> float:
        """Equation (19) of the paper."""
        var_filter_prev, _ = next(var_filter_gen)
        return (
            (self._alpha_1 * self._alpha_3 * var_filter_prev + self._beta_2)
            / (self._alpha_3 * self._alpha_3 * var_filter_prev + self._beta_3)
        )

    def compute_gamma_n_nm1(self, gamma_n_n: float, gamma_nm1_nm1: float) -> float:
        """Equation (20) of the paper."""
        return (
            (self._alpha_1 - self._alpha_3 * gamma_n_n) * gamma_nm1_nm1
            + self._alpha_2 - self._alpha_4 * gamma_n_n
        )

    def compute_gamma_i_n(self, gamma_n_n: float, gamma_i_nm1: float) -> float:
        """Equation (21) of the paper."""
        return (self._alpha_1 - self._alpha_3 * gamma_n_n) * gamma_i_nm1

    def compute_gamma_n_npk(self, gamma_n_n: float, a_k: np.ndarray) -> float:
        """Equation (23) of the paper."""
        return a_k[0, 0] * gamma_n_n + a_k[0, 1]

    def compute_gamma_i_npk(self, gamma_i_n: float, a_k: np.ndarray) -> float:
        """Equation (24) of the paper."""
        return a_k[0, 0] * gamma_i_n

    def compute_gamma(self) -> np.ndarray:
        """Build the (min_index x n_samples) Gamma table."""
        # Variance recursion is needed only for the filtering region.
        deterministic_filter = PMMFilter1D(None, self._params, self._n_samples)
        var_filter_gen = deterministic_filter.var_filter_generator()

        tab_gamma = np.zeros(shape=(self._min_index, self._n_samples))

        for col in range(0, self._min_index):
            if col == 0:
                tab_gamma[0, 0] = self._b  # Equation (18).
                continue
            tab_gamma[col, col] = self.compute_gamma_n_n(var_filter_gen)
            tab_gamma[col - 1, col] = self.compute_gamma_n_nm1(
                tab_gamma[col, col], tab_gamma[col - 1, col - 1]
            )
            for row in range(col - 2, -1, -1):
                tab_gamma[row, col] = self.compute_gamma_i_n(
                    tab_gamma[col, col], tab_gamma[row, col - 1]
                )

        # Prediction region.
        if self._start_predict_index + 1 < self._n_samples:
            power_a_gen = self._params.power_a_generator(
                self._n_samples - self._start_predict_index - 1
            )
            for col in range(self._min_index, self._n_samples):
                a_k = next(power_a_gen)
                row = self._start_predict_index
                tab_gamma[row, col] = self.compute_gamma_n_npk(
                    tab_gamma[row, self._start_predict_index], a_k
                )
                for row in range(self._start_predict_index - 1, -1, -1):
                    tab_gamma[row, col] = self.compute_gamma_i_npk(
                        tab_gamma[row, self._start_predict_index], a_k
                    )

        return tab_gamma

    # -------------------------------------------- MSE difference and absolute MSE

    def compute_instant_mse_diff(self, diff_gamma: np.ndarray) -> np.ndarray:
        """MSE difference (HMM - PMM) per instant from the PMM/HMM Gamma diff."""
        diff_th = np.zeros(shape=(self._n_samples,))

        # Filtering region.
        for col in range(0, self._min_index):
            sum_col = 0.0
            for i in range(0, col + 1):
                sum_inner = 0.0
                for j in range(0, col + 1):
                    if i == j:
                        e_ij = 1.0
                    else:
                        a_pow = np.linalg.matrix_power(self._a_matrix, abs(i - j))
                        e_ij = self._b * a_pow[1, 0] + a_pow[1, 1]
                    sum_inner += diff_gamma[j, col] * e_ij
                sum_col += diff_gamma[i, col] * sum_inner
            diff_th[col] = sum_col

        # Prediction region.
        for col in range(self._min_index, self._n_samples):
            sum_col = 0.0
            for i in range(0, self._start_predict_index + 1):
                sum_inner = 0.0
                for j in range(0, self._start_predict_index + 1):
                    if i == j:
                        e_ij = 1.0
                    else:
                        a_pow = np.linalg.matrix_power(self._a_matrix, abs(i - j))
                        e_ij = self._b * a_pow[1, 0] + a_pow[1, 1]
                    sum_inner += diff_gamma[j, col] * e_ij
                sum_col += diff_gamma[i, col] * sum_inner
            diff_th[col] = sum_col

        return diff_th

    def compute_th_mse_for_pmm(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(th_mse, th_mse_S)`` — instantaneous theoretical MSE."""
        th_mse = np.zeros(shape=(self._n_samples,))
        th_mse_s = np.zeros(shape=(self._n_samples, 2, 2))

        # Filtering region.
        deterministic_filter = PMMFilter1D(None, self._params, self._n_samples)
        var_filter_gen = deterministic_filter.var_filter_generator()
        for col in range(0, self._min_index):
            th_mse[col], th_mse_s[col] = next(var_filter_gen)

        # Prediction region.
        if self._start_predict_index + 1 < self._n_samples:
            _, s_n = next(var_filter_gen)
            th_mse[self._start_predict_index + 1] = s_n[0, 0]
            th_mse_s[self._start_predict_index + 1] = s_n
            predictor = PMMPredictor1D(
                self._params, self._params, self._params,
                self._n_samples, self._start_predict_index,
            )
            n_predict = self._n_samples - (self._start_predict_index + 1) - 1
            var_predict_gen = predictor.var_predict_generator(n_predict, s_n)
            for col in range(self._start_predict_index + 2, self._n_samples):
                th_mse_s[col] = next(var_predict_gen)
                th_mse[col] = th_mse_s[col, 0, 0]

        return th_mse, th_mse_s


def run_one_experiment(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int,
    start_predict_index: int,
    predict_threshold: float,
    data_dir: str,
    plotter: PlotManager,
) -> dict:
    """Compute theoretical MSE for both PMM and HMM, plot, and return a result dict."""
    min_index = min(start_predict_index + 1, n_samples)

    pmm_th = TheoreticalMSE(pmm_params, n_samples, start_predict_index)
    tab_gamma_pmm = pmm_th.compute_gamma()

    hmm_th = TheoreticalMSE(hmm_params, n_samples, start_predict_index)
    tab_gamma_hmm = hmm_th.compute_gamma()

    th_mse_pmm, th_mse_pmm_s = pmm_th.compute_th_mse_for_pmm()
    diff_th = pmm_th.compute_instant_mse_diff(tab_gamma_pmm - tab_gamma_hmm)
    th_mse_hmm = th_mse_pmm + diff_th

    surf_th_filter = float(np.sum(diff_th[0:min_index]))
    surf_th_predict = float(np.sum(diff_th[min_index - 1 :]))

    # First index past the threshold in the prediction region.
    threshold_index = -1
    for col in range(min(n_samples, start_predict_index + 1), n_samples):
        if diff_th[col] < predict_threshold:
            threshold_index = col - min(n_samples, start_predict_index + 1)
            break

    last_th_filter_pmm = th_mse_pmm[min_index - 1]
    last_th_filter_pmm_s = th_mse_pmm_s[min_index - 1]
    last_th_predict_pmm = th_mse_pmm[-1]
    last_th_predict_pmm_s = th_mse_pmm_s[-1]
    last_th_filter_hmm = th_mse_hmm[min_index - 1]
    last_th_predict_hmm = th_mse_hmm[-1]

    # Compare with prior numerical estimates if available.
    numpy_dir = Path(data_dir) / "Numpy"
    glob_pattern = f"NumInstantDiffMSE_FilterPredict_*_{start_predict_index}_*.npy"
    files = sorted(str(p) for p in numpy_dir.glob(glob_pattern))

    plotter.plot_instant_th_mse(
        "ThInstantMSE_PMM",
        "PMM_tabMeanMSEInstantFilterPredict_X",
        "PMM_tabStdMSEInstantFilterPredict_X",
        th_mse_pmm, files, color=1,
    )
    plotter.plot_instant_th_mse(
        "ThInstantMSE_HMM",
        "HMM_tabMeanMSEInstantFilterPredict_X",
        "HMM_tabStdMSEInstantFilterPredict_X",
        th_mse_hmm, files, color=2,
    )
    plotter.plot_instant_diff_th_mse(
        "ThInstantDiffMSE", "diffNum_PMM_HMM_FilterPredict",
        diff_th, files,
    )

    result: dict = {
        "n_samples": n_samples,
        "start_predict_index": start_predict_index,
        "predict_threshold": predict_threshold,
        "tuple_param_pmm": pmm_params.get_abcde(),
        "Gamma_PMM": pmm_params.get_gamma(),
        "det_Gamma_PMM": np.linalg.det(pmm_params.get_gamma()),
        "is_pmm_actually_hmm": pmm_params.is_hmm(),
        "A_PMM": pmm_params.get_a_matrix(),
        "det_A_PMM": np.linalg.det(pmm_params.get_a_matrix()),
        "BBt_PMM": pmm_params.get_bbt(),
        "det_BBt_PMM": np.linalg.det(pmm_params.get_bbt()),
        "tuple_param_hmm": hmm_params.get_abcde(),
        "Gamma_HMM": hmm_params.get_gamma(),
        "det_Gamma_HMM": np.linalg.det(hmm_params.get_gamma()),
        "is_hmm_actually_hmm": hmm_params.is_hmm(),
        "A_HMM": hmm_params.get_a_matrix(),
        "det_A_HMM": np.linalg.det(hmm_params.get_a_matrix()),
        "BBt_HMM": hmm_params.get_bbt(),
        "det_BBt_HMM": np.linalg.det(hmm_params.get_bbt()),
        "surf_th_filter": surf_th_filter,
        "surf_th_predict": surf_th_predict,
        "threshold_index": threshold_index,
        "last_th_filter_pmm": last_th_filter_pmm,
        "last_th_filter_pmm_s": last_th_filter_pmm_s,
        "last_th_predict_pmm": last_th_predict_pmm,
        "last_th_predict_pmm_s": last_th_predict_pmm_s,
        "last_th_filter_hmm": last_th_filter_hmm,
        "last_th_predict_hmm": last_th_predict_hmm,
    }

    # Peak detection: filtered MSE > first predicted MSE.
    peak_pmm = False
    peak_hmm = False
    if min_index < n_samples:
        if th_mse_pmm[min_index - 1] > th_mse_pmm[min_index]:
            peak_pmm = True
        if th_mse_hmm[min_index - 1] > th_mse_hmm[min_index]:
            peak_hmm = True
    result["peak_pmm"] = peak_pmm
    result["peak_hmm"] = peak_hmm

    # Spectral data.
    pmm_eigvals_cov, pmm_eigvecs_cov = np.linalg.eig(pmm_params.get_gamma())
    pmm_eigvals_a, pmm_eigvecs_a = np.linalg.eig(pmm_params.get_a_matrix())
    pmm_eigvals_bbt, pmm_eigvecs_bbt = np.linalg.eig(pmm_params.get_bbt())
    hmm_eigvals_cov, hmm_eigvecs_cov = np.linalg.eig(hmm_params.get_gamma())
    hmm_eigvals_a, hmm_eigvecs_a = np.linalg.eig(hmm_params.get_a_matrix())
    hmm_eigvals_bbt, hmm_eigvecs_bbt = np.linalg.eig(hmm_params.get_bbt())
    result.update(
        PMM_eigvals_cov=pmm_eigvals_cov, PMM_eigvecs_cov=pmm_eigvecs_cov,
        PMM_eigvals_BBt=pmm_eigvals_bbt, PMM_eigvecs_BBt=pmm_eigvecs_bbt,
        PMM_eigvals_A=pmm_eigvals_a, PMM_eigvecs_A=pmm_eigvecs_a,
        HMM_eigvals_cov=hmm_eigvals_cov, HMM_eigvecs_cov=hmm_eigvecs_cov,
        HMM_eigvals_BBt=hmm_eigvals_bbt, HMM_eigvecs_BBt=hmm_eigvecs_bbt,
        HMM_eigvals_A=hmm_eigvals_a, HMM_eigvecs_A=hmm_eigvecs_a,
    )

    result["sigma1_eq_sigma2"] = th_mse_pmm[0] == th_mse_pmm[1]
    result["sigma_12345_equal"] = (
        (th_mse_pmm[0] == th_mse_pmm[1])
        and (th_mse_pmm[1] == th_mse_pmm[2])
        and (th_mse_pmm[2] == th_mse_pmm[3])
        and (th_mse_pmm[3] == th_mse_pmm[4])
    )

    beta_1, beta_2, beta_3 = pmm_params.get_beta_123()
    alpha_1, alpha_2, alpha_3, alpha_4 = pmm_params.get_alpha_1234()

    # Filtering MSE asymptote (Section 5.1 of the paper).
    o = alpha_3**2
    p = beta_3 * (1 - alpha_1**2) - beta_1 * alpha_3**2 + 2 * beta_2 * alpha_1 * alpha_3
    q = beta_2**2 - beta_1 * beta_3
    delta = p * p - 4 * o * q
    if delta < -EPS:
        filter_limit = (o, p, q, delta, np.nan, np.nan)
    elif abs(delta) <= EPS:
        if abs(o) > EPS:
            filter_limit = (o, p, q, delta, -p / (2 * o), -p / (2 * o))
        else:
            filter_limit = (o, p, q, delta, np.nan, np.nan)
    elif abs(o) > EPS:
        l_1 = (-p + math.sqrt(delta)) / (2 * o)
        l_2 = (-p - math.sqrt(delta)) / (2 * o)
        filter_limit = (o, p, q, delta, l_1, l_2)
    elif p != 0.0:
        filter_limit = (o, p, q, delta, -q / p, np.nan)
    else:
        filter_limit = (o, p, q, delta, np.nan, np.nan)

    # Prediction smoothing matrix Lambda (Section 6.1 of the paper).
    o, p, q = 1.0 - alpha_1**2, -2 * alpha_1 * alpha_2, -alpha_2**2
    r, s, t = -alpha_1 * alpha_3, 1 - alpha_1 * alpha_4 - alpha_2 * alpha_3, -alpha_2 * alpha_4
    u, v, w = -alpha_3**2, -2 * alpha_3 * alpha_4, 1.0 - alpha_4**2
    lambda_pmm = np.array([[o, p, q], [r, s, t], [u, v, w]])
    det_lambda_pmm = np.linalg.det(lambda_pmm)
    beta_vec = np.array([beta_1, beta_2, beta_3])

    if det_lambda_pmm > 10 * EPS:
        sol = np.dot(np.linalg.inv(lambda_pmm), beta_vec)
        smoothing = (sol[0], sol[1], sol[2])
    else:
        # Cramer's rule fallback.
        l0 = lambda_pmm.copy(); l0[:, 0] = beta_vec.T
        l1 = lambda_pmm.copy(); l1[:, 1] = beta_vec.T
        l2 = lambda_pmm.copy(); l2[:, 2] = beta_vec.T
        det_l0, det_l1, det_l2 = (np.linalg.det(m) for m in (l0, l1, l2))
        if det_l0 > EPS or det_l1 > EPS or det_l2 > EPS:
            smoothing = (None, None, None)  # no solution
        else:
            sol = sp.linalg.lstsq(lambda_pmm, beta_vec)[0]
            smoothing = (sol[0], sol[1], sol[2])

    result["Lambda_PMM"] = lambda_pmm
    result["det_Lambda_PMM"] = det_lambda_pmm
    result["smoothing"] = smoothing
    result["filter_limit_pmm"] = filter_limit

    return result
