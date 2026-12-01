"""Theoretical (closed-form) MSE recursion for PMM filtering and prediction.

Implements equations (18)–(24) of the IEEE CMCSI 2023 paper, computing the
covariance scalars ``Gamma`` between conditional expectations of the PMM and
HMM models, and the analytic prediction MSE.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy as sp

from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.inference.pmm_predictor import PMMPredictor1D
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.utils.parser import EPS
from pmmforecast.utils.plot import PlotManager


@dataclass(frozen=True)
class FilterLimitQuadratic:
    """Closed-form roots of the filter-MSE quadratic ``O*l^2 + P*l + Q = 0``.

    See Section 5.1 of the paper. The two real roots ``l1`` and ``l2`` are
    candidate asymptotes for ``Var[X_n | Y_1^n]`` as ``n -> infty``; ``NaN``
    when the discriminant is negative or both leading coefficients vanish.

    Attributes
    ----------
    o, p, q
        Quadratic coefficients computed from ``(alpha_1, alpha_3, beta_*)``.
    delta
        Discriminant ``p**2 - 4 * o * q``.
    l1, l2
        Real roots, or ``NaN`` when the equation has no real solution.
    """

    o: float
    p: float
    q: float
    delta: float
    l1: float
    l2: float


class TheoreticalMSE:
    """Closed-form MSE recursion for one PMM model.

    Computes the covariance table ``Gamma_{i,n}`` between filtered/predicted
    estimators, then the corresponding instantaneous MSE.

    Cost: :meth:`compute_th_mse_for_pmm` and :meth:`compute_instant_mse_diff_vs`
    run in ``O(n_samples)`` time and memory. The paper-faithful pair
    :meth:`compute_gamma` + :meth:`compute_instant_mse_diff` (equations
    (18)–(24)) builds a ``(start_predict_index + 1) x n_samples`` table and a
    dense ``E[Y_i Y_j]`` Toeplitz matrix on first use (``8 n_samples**2``
    bytes: 3.7 GB at ``n_samples = 21 600``) ; prefer
    :meth:`compute_instant_mse_diff_vs` for long series.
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

        # `_a_powers[k]` holds A**k for k = 0 .. n_samples-1 (O(n_samples)).
        self._a_powers: list[np.ndarray] = [np.eye(2)]
        for _ in range(1, n_samples):
            self._a_powers.append(self._a_powers[-1].dot(self._a_matrix))
        self._yy_cache: np.ndarray | None = None

    @property
    def _yy(self) -> np.ndarray:
        """Dense ``E[Y_i Y_j]`` matrix, built on first use (``O(n_samples**2)`` memory).

        ``E[Y_i Y_j] = b * (A^|i-j|)[1, 0] + (A^|i-j|)[1, 1]`` for ``i != j``
        and 1 on the diagonal ; Toeplitz, so built from its first row.
        """
        if self._yy_cache is None:
            first_row = np.empty(self._n_samples)
            first_row[0] = 1.0
            for k in range(1, self._n_samples):
                a_pow = self._a_powers[k]
                first_row[k] = self._b * a_pow[1, 0] + a_pow[1, 1]
            self._yy_cache = sp.linalg.toeplitz(first_row)
        return self._yy_cache

    # -------------------------------------------- closed-form Gamma recursion

    def compute_gamma_n_n(
        self,
        var_filter_gen: Iterator[tuple[float, np.ndarray]],
    ) -> float:
        """Equation (19) of the paper."""
        var_filter_prev, _ = next(var_filter_gen)
        return (self._alpha_1 * self._alpha_3 * var_filter_prev + self._beta_2) / (
            self._alpha_3 * self._alpha_3 * var_filter_prev + self._beta_3
        )

    def compute_gamma_n_nm1(self, gamma_n_n: float, gamma_nm1_nm1: float) -> float:
        """Equation (20) of the paper."""
        return (self._alpha_1 - self._alpha_3 * gamma_n_n) * gamma_nm1_nm1 + self._alpha_2 - self._alpha_4 * gamma_n_n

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
            tab_gamma[col - 1, col] = self.compute_gamma_n_nm1(tab_gamma[col, col], tab_gamma[col - 1, col - 1])
            for row in range(col - 2, -1, -1):
                tab_gamma[row, col] = self.compute_gamma_i_n(tab_gamma[col, col], tab_gamma[row, col - 1])

        # Prediction region — re-use the pre-computed A^k table from __init__
        # rather than spinning a fresh generator (the value at col is A^k with
        # k = col - min_index + 1, which is at most n_samples - 1).
        if self._start_predict_index + 1 < self._n_samples:
            for col in range(self._min_index, self._n_samples):
                a_k = self._a_powers[col - self._min_index + 1]
                row = self._start_predict_index
                tab_gamma[row, col] = self.compute_gamma_n_npk(tab_gamma[row, self._start_predict_index], a_k)
                for row in range(self._start_predict_index - 1, -1, -1):
                    tab_gamma[row, col] = self.compute_gamma_i_npk(tab_gamma[row, self._start_predict_index], a_k)

        return tab_gamma

    # -------------------------------------------- MSE difference and absolute MSE

    def compute_instant_mse_diff(self, diff_gamma: np.ndarray) -> np.ndarray:
        """MSE difference (HMM - PMM) per instant from the PMM/HMM Gamma diff.

        Vectorised since v0.12.0: uses the Toeplitz matrix ``self._yy``
        (built on first call, ``O(n²)`` memory) so the cost is **O(n²)** per
        column — a single ``d.T @ YY @ d`` quadratic form — instead of the
        original triple-loop with ``np.linalg.matrix_power`` calls inside,
        which was **O(n³ log n)**. The numerical result is mathematically
        identical (a re-association of the same sum); see
        ``test_theoretical_matches_numerical_filtering``.
        """
        diff_th = np.zeros(shape=(self._n_samples,))

        # Filtering region: column k uses the (k+1) past observations.
        for col in range(0, self._min_index):
            size = col + 1
            d = diff_gamma[:size, col]
            diff_th[col] = float(d.dot(self._yy[:size, :size]).dot(d))

        # Prediction region: the past-observation window stays fixed at
        # start_predict_index + 1, so we slice the YY block once and re-use it.
        if self._min_index < self._n_samples:
            size = self._start_predict_index + 1
            yy_block = self._yy[:size, :size]
            for col in range(self._min_index, self._n_samples):
                d = diff_gamma[:size, col]
                diff_th[col] = float(d.dot(yy_block).dot(d))

        return diff_th

    def compute_instant_mse_diff_vs(self, other_params: ParamPMM) -> np.ndarray:
        """Excess MSE, per instant, of the filter/predictor built on ``other_params``.

        The data follow this instance's model. Returns ``MSE_other - MSE_self``
        for the estimate of ``X`` (filtering up to ``start_predict_index``,
        then forecasting), i.e. the same quantity as
        ``self.compute_instant_mse_diff(self.compute_gamma() - other.compute_gamma())``
        with ``other = TheoreticalMSE(other_params, ...)``, but in ``O(n)`` time
        and memory.

        Both filters are linear with deterministic gains, so
        ``V_n = (X_n, Y_n, e_self_n, e_other_n)`` follows a linear recursion
        whose ``4 x 4`` covariance is propagated step by step. Since the
        estimate of ``self`` is the conditional expectation, the excess MSE is
        ``Var[e_other_n - e_self_n]`` (orthogonality). In the forecast region
        each estimate is the ``X`` row of its own ``A^k`` applied to
        ``(e_split, y_split)``.
        """
        n = self._n_samples
        n_filter = self._min_index
        true_a = self._a_matrix
        other_a = other_params.get_a_matrix()
        gain_self = _filter_gains(self._params, n_filter)
        gain_other = _filter_gains(other_params, n_filter)

        diff = np.zeros(n)
        mix = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, gain_self[0]], [0.0, gain_other[0]]])
        cov = mix @ self._params.get_gamma_0() @ mix.T
        diff[0] = cov[3, 3] + cov[2, 2] - 2.0 * cov[2, 3]
        bbt = self._params.get_bbt()
        for k in range(1, n_filter):
            g_s, g_o = gain_self[k], gain_other[k]
            trans = np.array(
                [
                    [true_a[0, 0], true_a[0, 1], 0.0, 0.0],
                    [true_a[1, 0], true_a[1, 1], 0.0, 0.0],
                    [
                        g_s * true_a[1, 0],
                        true_a[0, 1],  # (a2 - g a4) + g a4: same A for filter and data
                        true_a[0, 0] - g_s * true_a[1, 0],
                        0.0,
                    ],
                    [
                        g_o * true_a[1, 0],
                        other_a[0, 1] - g_o * other_a[1, 1] + g_o * true_a[1, 1],
                        0.0,
                        other_a[0, 0] - g_o * other_a[1, 0],
                    ],
                ]
            )
            noise = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, g_s], [0.0, g_o]])
            cov = trans @ cov @ trans.T + noise @ bbt @ noise.T
            diff[k] = cov[3, 3] + cov[2, 2] - 2.0 * cov[2, 3]

        pow_self, pow_other = np.eye(2), np.eye(2)
        for col in range(n_filter, n):
            pow_self, pow_other = pow_self @ true_a, pow_other @ other_a
            weights = np.array([0.0, pow_other[0, 1] - pow_self[0, 1], -pow_self[0, 0], pow_other[0, 0]])
            diff[col] = float(weights @ cov @ weights)
        return diff

    def compute_th_mse_for_pmm(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(th_mse, th_mse_S)`` — instantaneous theoretical MSE.

        * ``th_mse`` (shape ``(n,)``) is the squared error of the **X**
          estimate only: ``Var[X_n | Y_1^n]`` up to the split (filtering),
          then the k-step forecast variance of ``X`` after it.
        * ``th_mse_S`` (shape ``(n, 2, 2)``) is the covariance of
          ``Z = (X, Y)``: ``Var[Z_n | Y_1^{n-1}]`` in the filtering region
          and ``Var[Z_{n+k} | Y_1^n]`` in the forecast region. Its ``(Y, Y)``
          entry ``th_mse_S[:, 1, 1]`` is therefore the theoretical MSE of the
          **Y** forecast. Before the split it is the one-step-ahead
          predictive variance of ``Y_n``, not ``0`` as in the empirical
          ``mse_y`` of :meth:`PMMPredictor1D.run` (where ``Y`` is observed).
        """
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
                self._params,
                self._params,
                self._params,
                self._n_samples,
                self._start_predict_index,
            )
            n_predict = self._n_samples - (self._start_predict_index + 1) - 1
            var_predict_gen = predictor.var_predict_generator(n_predict, s_n)
            for col in range(self._start_predict_index + 2, self._n_samples):
                th_mse_s[col] = next(var_predict_gen)
                th_mse[col] = th_mse_s[col, 0, 0]

        return th_mse, th_mse_s


def _filter_gains(params: ParamPMM, n: int) -> np.ndarray:
    """Deterministic filter gains ``S_n[0, 1] / S_n[1, 1]`` for ``n`` steps."""
    gains = np.empty(n)
    var_gen = PMMFilter1D(None, params, n).var_filter_generator()
    for k in range(n):
        _, s_n = next(var_gen)
        gains[k] = s_n[0, 1] / s_n[1, 1]
    return gains


# ---------------------------------------------------------------------------
# Helpers used by run_one_experiment — each isolated so it is independently
# testable and so the orchestrator stays a thin assembly.
# ---------------------------------------------------------------------------


def _basic_param_summary(name: str, params: ParamPMM) -> dict[str, Any]:
    """Return the basic summary keys for one model (PMM or HMM).

    Keys (all snake_case since v0.10.0; the legacy PascalCase variants
    ``Gamma_PMM`` / ``BBt_PMM`` / ``A_PMM`` were dropped):
    ``tuple_param_<name>``, ``gamma_<name>``, ``det_gamma_<name>``,
    ``a_<name>``, ``det_a_<name>``, ``bbt_<name>``, ``det_bbt_<name>``,
    ``is_<name>_actually_hmm``.
    """
    return {
        f"tuple_param_{name}": params.get_abcde(),
        f"gamma_{name}": params.get_gamma(),
        f"det_gamma_{name}": np.linalg.det(params.get_gamma()),
        f"is_{name}_actually_hmm": params.is_hmm(),
        f"a_{name}": params.get_a_matrix(),
        f"det_a_{name}": np.linalg.det(params.get_a_matrix()),
        f"bbt_{name}": params.get_bbt(),
        f"det_bbt_{name}": np.linalg.det(params.get_bbt()),
    }


def _collect_spectral_data(name: str, params: ParamPMM) -> dict[str, np.ndarray]:
    """Return eigenvalue / eigenvector pairs for ``Gamma``, ``A`` and ``BBt``.

    Keys (snake_case since v0.10.0):
    ``<name>_eigvals_gamma``, ``<name>_eigvecs_gamma``,
    ``<name>_eigvals_a``,     ``<name>_eigvecs_a``,
    ``<name>_eigvals_bbt``,   ``<name>_eigvecs_bbt``.
    """
    eig_cov_v, eig_cov_w = np.linalg.eig(params.get_gamma())
    eig_a_v, eig_a_w = np.linalg.eig(params.get_a_matrix())
    eig_bbt_v, eig_bbt_w = np.linalg.eig(params.get_bbt())
    return {
        f"{name}_eigvals_gamma": eig_cov_v,
        f"{name}_eigvecs_gamma": eig_cov_w,
        f"{name}_eigvals_a": eig_a_v,
        f"{name}_eigvecs_a": eig_a_w,
        f"{name}_eigvals_bbt": eig_bbt_v,
        f"{name}_eigvecs_bbt": eig_bbt_w,
    }


def _compute_filter_quadratic(params: ParamPMM) -> FilterLimitQuadratic:
    """Solve ``O*l^2 + P*l + Q = 0`` (Section 5.1 of the paper).

    Handles the four degenerate cases (``delta < 0``, ``delta == 0`` with or
    without ``o == 0``, ``delta > 0`` with ``o == 0``) by emitting ``NaN``
    where the corresponding root is undefined.
    """
    alpha_1, _, alpha_3, _ = params.get_alpha_1234()
    beta_1, beta_2, beta_3 = params.get_beta_123()

    o = alpha_3**2
    p = beta_3 * (1 - alpha_1**2) - beta_1 * alpha_3**2 + 2 * beta_2 * alpha_1 * alpha_3
    q = beta_2**2 - beta_1 * beta_3
    delta = p * p - 4 * o * q

    if delta < -EPS:
        l1 = l2 = math.nan
    elif abs(delta) <= EPS:
        if abs(o) > EPS:
            l1 = l2 = -p / (2 * o)
        else:
            l1 = l2 = math.nan
    elif abs(o) > EPS:
        l1 = (-p + math.sqrt(delta)) / (2 * o)
        l2 = (-p - math.sqrt(delta)) / (2 * o)
    elif p != 0.0:
        l1 = -q / p
        l2 = math.nan
    else:
        l1 = l2 = math.nan
    return FilterLimitQuadratic(o=o, p=p, q=q, delta=delta, l1=l1, l2=l2)


def _compute_smoothing_lambda(
    params: ParamPMM,
) -> tuple[np.ndarray, float, tuple]:
    """Build ``Lambda``, return ``(Lambda, det(Lambda), smoothing_solution)``.

    ``smoothing_solution`` is a 3-tuple ``(s_xx_inf, s_xy_inf, s_yy_inf)`` —
    the entries of the prediction-covariance fixed point. Falls back to
    ``(None, None, None)`` if the system has no solution.
    """
    alpha_1, alpha_2, alpha_3, alpha_4 = params.get_alpha_1234()
    beta_1, beta_2, beta_3 = params.get_beta_123()

    o, p, q = 1.0 - alpha_1**2, -2 * alpha_1 * alpha_2, -(alpha_2**2)
    r, s, t = -alpha_1 * alpha_3, 1 - alpha_1 * alpha_4 - alpha_2 * alpha_3, -alpha_2 * alpha_4
    u, v, w = -(alpha_3**2), -2 * alpha_3 * alpha_4, 1.0 - alpha_4**2
    lambda_pmm = np.array([[o, p, q], [r, s, t], [u, v, w]])
    det_lambda_pmm = float(np.linalg.det(lambda_pmm))
    beta_vec = np.array([beta_1, beta_2, beta_3])

    if det_lambda_pmm > 10 * EPS:
        # ``np.linalg.solve`` is numerically more stable and faster than
        # ``np.linalg.inv(...) @ ...``: it factorises Lambda once instead
        # of computing a full inverse just to multiply it by a vector.
        sol = np.linalg.solve(lambda_pmm, beta_vec)
        smoothing: tuple = (sol[0], sol[1], sol[2])
        return lambda_pmm, det_lambda_pmm, smoothing

    # Cramer's rule fallback when det Lambda is ~ 0.
    l0 = lambda_pmm.copy()
    l0[:, 0] = beta_vec.T
    l1m = lambda_pmm.copy()
    l1m[:, 1] = beta_vec.T
    l2m = lambda_pmm.copy()
    l2m[:, 2] = beta_vec.T
    det_l0, det_l1, det_l2 = (np.linalg.det(m) for m in (l0, l1m, l2m))
    if det_l0 > EPS or det_l1 > EPS or det_l2 > EPS:
        return lambda_pmm, det_lambda_pmm, (None, None, None)
    sol = sp.linalg.lstsq(lambda_pmm, beta_vec)[0]
    return lambda_pmm, det_lambda_pmm, (sol[0], sol[1], sol[2])


def _peak_detection(
    th_mse_pmm: np.ndarray,
    th_mse_hmm: np.ndarray,
    min_index: int,
    n_samples: int,
) -> tuple[bool, bool]:
    """``True`` if filter-region last MSE > predict-region first MSE."""
    if min_index >= n_samples:
        return False, False
    return (
        bool(th_mse_pmm[min_index - 1] > th_mse_pmm[min_index]),
        bool(th_mse_hmm[min_index - 1] > th_mse_hmm[min_index]),
    )


def _sigma_equality_flags(th_mse_pmm: np.ndarray) -> dict[str, bool]:
    """Diagnostic flags on equality of the first few MSE values."""
    return {
        "sigma1_eq_sigma2": bool(th_mse_pmm[0] == th_mse_pmm[1]),
        "sigma_12345_equal": bool(
            (th_mse_pmm[0] == th_mse_pmm[1])
            and (th_mse_pmm[1] == th_mse_pmm[2])
            and (th_mse_pmm[2] == th_mse_pmm[3])
            and (th_mse_pmm[3] == th_mse_pmm[4])
        ),
    }


def _plot_th_results(
    plotter: PlotManager,
    th_mse_pmm: np.ndarray,
    th_mse_hmm: np.ndarray,
    diff_th: np.ndarray,
    files: list[str],
) -> None:
    """Three plots: PMM theoretical, HMM theoretical, PMM-vs-HMM diff."""
    plotter.plot_instant_th_mse(
        "ThInstantMSE_PMM",
        "PMM_tabMeanMSEInstantFilterPredict_X",
        "PMM_tabStdMSEInstantFilterPredict_X",
        th_mse_pmm,
        files,
        color=1,
    )
    plotter.plot_instant_th_mse(
        "ThInstantMSE_HMM",
        "HMM_tabMeanMSEInstantFilterPredict_X",
        "HMM_tabStdMSEInstantFilterPredict_X",
        th_mse_hmm,
        files,
        color=2,
    )
    plotter.plot_instant_diff_th_mse(
        "ThInstantDiffMSE",
        "diffNum_PMM_HMM_FilterPredict",
        diff_th,
        files,
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_one_experiment(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int,
    start_predict_index: int,
    predict_threshold: float,
    data_dir: str,
    plotter: PlotManager,
) -> dict:
    """Compute theoretical MSE for both PMM and HMM, plot, and return a result dict.

    Coordinator only — most logic lives in the helpers above so each piece
    is independently testable.
    """
    min_index = min(start_predict_index + 1, n_samples)

    # Per-instant theoretical MSE and HMM excess MSE, both O(n_samples).
    pmm_th = TheoreticalMSE(pmm_params, n_samples, start_predict_index)
    th_mse_pmm, th_mse_pmm_s = pmm_th.compute_th_mse_for_pmm()
    diff_th = pmm_th.compute_instant_mse_diff_vs(hmm_params)
    th_mse_hmm = th_mse_pmm + diff_th

    # First index past the prediction-MSE threshold (relative to prediction start).
    threshold_index = -1
    for col in range(min(n_samples, start_predict_index + 1), n_samples):
        if diff_th[col] < predict_threshold:
            threshold_index = col - min(n_samples, start_predict_index + 1)
            break

    # Compare with prior numerical estimates (if any are on disk).
    numpy_dir = Path(data_dir) / "Numpy"
    glob_pattern = f"NumInstantDiffMSE_FilterPredict_*_{start_predict_index}_*.npy"
    files = sorted(str(p) for p in numpy_dir.glob(glob_pattern))
    _plot_th_results(plotter, th_mse_pmm, th_mse_hmm, diff_th, files)

    # Algebraic boundaries (filter quadratic + smoothing Lambda).
    filter_limit = _compute_filter_quadratic(pmm_params)
    lambda_pmm, det_lambda_pmm, smoothing = _compute_smoothing_lambda(pmm_params)

    peak_pmm, peak_hmm = _peak_detection(th_mse_pmm, th_mse_hmm, min_index, n_samples)

    # Assemble the result dict.
    result: dict = {
        "n_samples": n_samples,
        "start_predict_index": start_predict_index,
        "predict_threshold": predict_threshold,
        "surf_th_filter": float(np.sum(diff_th[0:min_index])),
        "surf_th_predict": float(np.sum(diff_th[min_index - 1 :])),
        "threshold_index": threshold_index,
        "last_th_filter_pmm": th_mse_pmm[min_index - 1],
        "last_th_filter_pmm_s": th_mse_pmm_s[min_index - 1],
        "last_th_predict_pmm": th_mse_pmm[-1],
        "last_th_predict_pmm_s": th_mse_pmm_s[-1],
        "last_th_filter_hmm": th_mse_hmm[min_index - 1],
        "last_th_predict_hmm": th_mse_hmm[-1],
        "peak_pmm": peak_pmm,
        "peak_hmm": peak_hmm,
        "lambda_pmm": lambda_pmm,
        "det_lambda_pmm": det_lambda_pmm,
        "smoothing": smoothing,
        "filter_limit_pmm": filter_limit,
    }
    result.update(_basic_param_summary("pmm", pmm_params))
    result.update(_basic_param_summary("hmm", hmm_params))
    result.update(_collect_spectral_data("pmm", pmm_params))
    result.update(_collect_spectral_data("hmm", hmm_params))
    result.update(_sigma_equality_flags(th_mse_pmm))
    return result
